// Runs a compiled suanpan network on a GPU (Vulkan compute), from the same
// memory images the RTL testbench and the FPGA build read (build/<network>:
// cfg.hex, weights.hex, params.hex, act.hex, buf<a..d>.hex, images.hex,
// tokpos.hex, meta.hex), one layer descriptor per dispatch of layer.comp,
// and compares every logit with golden_logits.hex. Like the hardware it runs
// the inputs one after another and never clears the buffers, so a decoder's
// KV caches carry over from one token to the next.
//
//   suanpan_gpu <network dir> [--spv layer.spv] [--n N] [--device I] [--a-aw 11]
#include <vulkan/vulkan.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char *FIELDS[][2] = {
    {"kw", "4"}, {"kh", "4"}, {"rd_words", "12"}, {"pix_step", "12"},
    {"row_step", "12"}, {"step_x", "12"}, {"step_y", "12"}, {"causal", "1"},
    {"org", "12"}, {"kv", "1"}, {"kvt", "1"}, {"rms", "1"}, {"act", "1"},
    {"act_sel", "3"}, {"in_w", "8"}, {"in_h", "8"}, {"pad", "4"}, {"stride", "4"},
    {"out_w", "8"}, {"out_h", "8"}, {"out_ch", "12"}, {"w_base", "20"},
    {"b_base", "12"}, {"pool", "1"}, {"last", "1"}, {"src_buf", "2"},
    {"dst_buf", "2"}, {"skip_buf", "2"}, {"skip_en", "1"}, {"skip_mult", "16"},
    {"lin", "1"}, {"wsrc_en", "1"}, {"wsrc_buf", "2"}, {"w_cstride", "12"},
    {"eye", "1"}, {"dst_base", "12"}, {"dst_pstride", "12"}, {"skip_base", "12"},
    {"smax", "1"}, {"sm_shift", "4"}, {"ln", "1"}, {"w4", "1"}};
const int N_FIELDS = sizeof(FIELDS) / sizeof(FIELDS[0]);  // indices as in layer.comp
const int NF = 48;                                        // ints per layer
enum { OUT_W = 18, OUT_H = 19, OUT_CH = 20, POOL = 23, LAST = 24, SMAX = 38, LN = 40,
       KVT = 10 };

[[noreturn]] void die(const std::string &msg) {
    fprintf(stderr, "suanpan_gpu: %s\n", msg.c_str());
    exit(2);
}

void check(VkResult r, const char *what) {
    if (r != VK_SUCCESS) die(std::string(what) + " failed (VkResult " + std::to_string(r) + ")");
}

std::vector<std::string> read_lines(const std::string &path, bool must = true) {
    std::ifstream f(path);
    if (!f) {
        if (must) die("cannot read " + path);
        return {};
    }
    std::vector<std::string> out;
    for (std::string s; std::getline(f, s);)
        if (!s.empty() && s[0] != '/') out.push_back(s);
    return out;
}

int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    die(std::string("bad hex digit ") + c);
}

// bits [pos, pos + width) of a hex string, MSB first
uint64_t bits(const std::string &h, int pos, int width) {
    uint64_t v = 0;
    for (int b = width - 1; b >= 0; b--) {
        int bit = pos + b, digit = (int)h.size() - 1 - bit / 4;
        int d = digit >= 0 ? hexval(h[digit]) : 0;
        v = (v << 1) | ((d >> (bit % 4)) & 1);
    }
    return v;
}

// a word of P lanes: lane k is byte k (bits 8k..8k+7)
void lanes(const std::string &h, int P, uint32_t *out) {
    for (int k = 0; k < P; k++) out[k] = (uint32_t)bits(h, 8 * k, 8);
}

int sext8(uint32_t b) { return (int)b - (b > 127 ? 256 : 0); }

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *map = nullptr;
    size_t size = 0;
};

struct Gpu {
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam = 0;
    VkPhysicalDeviceMemoryProperties memprops;
    std::string name;

    void init(int want) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "suanpan_gpu";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        check(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        if (!n) die("no Vulkan device");
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(inst, &n, devs.data());
        int pick = want;
        if (pick < 0) {   // the first discrete GPU, else device 0
            pick = 0;
            for (uint32_t i = 0; i < n; i++) {
                VkPhysicalDeviceProperties p;
                vkGetPhysicalDeviceProperties(devs[i], &p);
                if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pick = (int)i; break; }
            }
        }
        if (pick >= (int)n) die("no device " + std::to_string(pick));
        phys = devs[pick];
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(phys, &props);
        name = props.deviceName;
        VkPhysicalDeviceFeatures feats;
        vkGetPhysicalDeviceFeatures(phys, &feats);
        if (!feats.shaderInt64) die(name + " has no 64-bit integers in shaders");
        vkGetPhysicalDeviceMemoryProperties(phys, &memprops);
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
        qfam = nq;
        for (uint32_t i = 0; i < nq; i++)
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
        if (qfam == nq) die("no compute queue");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures en{};
        en.shaderInt64 = VK_TRUE;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &en;
        check(vkCreateDevice(phys, &dci, nullptr, &dev), "vkCreateDevice");
        vkGetDeviceQueue(dev, qfam, 0, &queue);
    }

    // host-visible and coherent, on the device if it has such memory
    Buffer buffer(size_t size) {
        Buffer b;
        b.size = size < 16 ? 16 : size;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = b.size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        check(vkCreateBuffer(dev, &bci, nullptr, &b.buf), "vkCreateBuffer");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, b.buf, &req);
        const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        int type = -1;
        for (VkMemoryPropertyFlags want : {host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host}) {
            for (uint32_t i = 0; i < memprops.memoryTypeCount && type < 0; i++)
                if ((req.memoryTypeBits >> i & 1) &&
                    (memprops.memoryTypes[i].propertyFlags & want) == want)
                    type = (int)i;
            if (type >= 0) break;
        }
        if (type < 0) die("no host-visible memory");
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = (uint32_t)type;
        check(vkAllocateMemory(dev, &mai, nullptr, &b.mem), "vkAllocateMemory");
        check(vkBindBufferMemory(dev, b.buf, b.mem, 0), "vkBindBufferMemory");
        check(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
        memset(b.map, 0, b.size);
        return b;
    }
};

struct Args {
    std::string net, spv = "build/gpu/layer.spv";
    long n = -1;
    int device = -1, a_aw = 11;
};

Args parse(int argc, char **argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value after " + s);
            return argv[++i];
        };
        if (s == "--spv") a.spv = next();
        else if (s == "--n") a.n = std::stol(next());
        else if (s == "--device") a.device = std::stoi(next());
        else if (s == "--a-aw") a.a_aw = std::stoi(next());
        else if (!s.empty() && s[0] == '-') die("unknown option " + s);
        else a.net = s;
    }
    if (a.net.empty())
        die("usage: suanpan_gpu <network dir> [--spv layer.spv] [--n N] [--device I] [--a-aw 11]");
    return a;
}

}  // namespace

int main(int argc, char **argv) {
    Args args = parse(argc, argv);
    const std::string d = args.net + "/";

    // ---- the network's memory images
    auto meta = read_lines(d + "meta.hex");
    if (meta.size() < 4) die("meta.hex is too short");
    long in_words = (long)bits(meta[0], 0, 32), n_layers = (long)bits(meta[1], 0, 32);
    long n_out = (long)bits(meta[2], 0, 32);
    int P = meta.size() > 4 ? (int)bits(meta[4], 0, 32) : 8;
    const int A = 1 << args.a_aw;

    std::vector<int32_t> lay(n_layers * NF, 0);
    auto cfg = read_lines(d + "cfg.hex");
    if ((long)cfg.size() < n_layers) die("cfg.hex has fewer layers than meta.hex");
    for (long l = 0; l < n_layers; l++) {
        int pos = 0;
        for (int f = 0; f < N_FIELDS; f++) {
            int w = atoi(FIELDS[f][1]);
            lay[l * NF + f] = (int32_t)bits(cfg[l], pos, w);
            pos += w;
        }
    }
    auto wl = read_lines(d + "weights.hex");
    std::vector<uint32_t> wb(wl.size() * P);
    for (size_t i = 0; i < wl.size(); i++) lanes(wl[i], P, &wb[i * P]);
    auto pl = read_lines(d + "params.hex");
    std::vector<uint64_t> prm(pl.size());
    for (size_t i = 0; i < pl.size(); i++) prm[i] = bits(pl[i], 0, 56);
    auto al = read_lines(d + "act.hex");
    std::vector<int32_t> act(al.size() < 256 ? 256 : al.size(), 0);
    for (size_t i = 0; i < al.size(); i++) act[i] = (int32_t)bits(al[i], 0, 8);
    auto il = read_lines(d + "images.hex");
    long n_img = in_words ? (long)il.size() / in_words : 0;
    auto tl = read_lines(d + "tokpos.hex", false);
    auto gl = read_lines(d + "golden_logits.hex");
    if ((long)gl.size() < n_img * n_out) n_img = (long)gl.size() / n_out;
    if (args.n >= 0 && args.n < n_img) n_img = args.n;

    // ---- the GPU
    Gpu g;
    g.init(args.device);
    Buffer b_bufs = g.buffer((size_t)4 * A * P * 4), b_w = g.buffer(wb.size() * 4),
           b_prm = g.buffer(prm.size() * 8), b_lay = g.buffer(lay.size() * 4),
           b_act = g.buffer(act.size() * 4), b_log = g.buffer((size_t)n_out * 8),
           b_st = g.buffer(48 * 4);
    memcpy(b_w.map, wb.data(), wb.size() * 4);
    memcpy(b_prm.map, prm.data(), prm.size() * 8);
    memcpy(b_lay.map, lay.data(), lay.size() * 4);
    memcpy(b_act.map, act.data(), act.size() * 4);
    int32_t *st = (int32_t *)b_st.map;
    st[1] = P;
    st[2] = A;
    st[3] = (int32_t)wl.size();
    for (int f = 0; f < 32; f++)   // nnc.EXP2: round(2^15 * 2^(-f/32))
        st[16 + f] = (int32_t)llround(32768.0 * pow(2.0, -f / 32.0));
    int32_t *bufs = (int32_t *)b_bufs.map;
    // constant tensors (and zeroed KV caches), preloaded once like the hardware
    for (int k = 0; k < 4; k++) {
        long addr = 0;
        for (auto &s : read_lines(d + "buf" + std::string(1, "abcd"[k]) + ".hex", false)) {
            if (s[0] == '@') { addr = std::stol(s.substr(1), nullptr, 16); continue; }
            uint32_t w[16];
            lanes(s, P, w);
            for (int j = 0; j < P; j++) bufs[(k * A + (addr & (A - 1))) * P + j] = sext8(w[j]);
            addr++;
        }
    }

    // ---- pipeline
    std::ifstream sf(args.spv, std::ios::binary);
    if (!sf) die("cannot read " + args.spv + " (make gpu builds it)");
    std::vector<char> spv((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size();
    smci.pCode = (const uint32_t *)spv.data();
    VkShaderModule sm;
    check(vkCreateShaderModule(g.dev, &smci, nullptr, &sm), "vkCreateShaderModule");
    Buffer *bindings[] = {&b_bufs, &b_w, &b_prm, &b_lay, &b_act, &b_log, &b_st};
    const uint32_t NB = 7;
    VkDescriptorSetLayoutBinding lb[NB];
    for (uint32_t i = 0; i < NB; i++)
        lb[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = NB;
    dslci.pBindings = lb;
    VkDescriptorSetLayout dsl;
    check(vkCreateDescriptorSetLayout(g.dev, &dslci, nullptr, &dsl), "descriptor set layout");
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl_layout;
    check(vkCreatePipelineLayout(g.dev, &plci, nullptr, &pl_layout), "pipeline layout");
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
    cpci.layout = pl_layout;
    VkPipeline pipe;
    check(vkCreateComputePipelines(g.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe), "pipeline");
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NB};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    VkDescriptorPool pool;
    check(vkCreateDescriptorPool(g.dev, &dpci, nullptr, &pool), "descriptor pool");
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet set;
    check(vkAllocateDescriptorSets(g.dev, &dsai, &set), "descriptor set");
    VkDescriptorBufferInfo dbi[NB];
    VkWriteDescriptorSet wds[NB];
    for (uint32_t i = 0; i < NB; i++) {
        dbi[i] = {bindings[i]->buf, 0, VK_WHOLE_SIZE};
        wds[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, i, 0, 1,
                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi[i], nullptr};
    }
    vkUpdateDescriptorSets(g.dev, NB, wds, 0, nullptr);

    // one command buffer for a whole inference: a dispatch per layer, each
    // waiting for the one before (the next layer reads what it wrote)
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = g.qfam;
    VkCommandPool cpool;
    check(vkCreateCommandPool(g.dev, &cpi, nullptr, &cpool), "command pool");
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb;
    check(vkAllocateCommandBuffers(g.dev, &cbai, &cb), "command buffer");
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(cb, &cbbi), "begin");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout, 0, 1, &set, 0, nullptr);
    long last_layer = n_layers;
    for (long l = 0; l < n_layers; l++) {
        const int32_t *f = &lay[l * NF];
        long rows = (long)f[OUT_W] * f[OUT_H], n = rows * f[OUT_CH], threads;
        if (f[SMAX] || f[LN]) threads = rows;
        else if (f[POOL]) threads = n * P;
        else if (f[LAST] || f[KVT]) threads = n;
        else threads = (n + P - 1) / P * P;
        int32_t li = (int32_t)l;
        vkCmdPushConstants(cb, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &li);
        vkCmdDispatch(cb, (uint32_t)((threads + 63) / 64), 1, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        if (f[LAST]) {
            if (n != n_out) die("the last layer has " + std::to_string(n) + " outputs, meta.hex " +
                                std::to_string(n_out));
            last_layer = l;
            break;   // the hardware stops at the last layer
        }
    }
    if (last_layer == n_layers) die("no layer is marked last");
    VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                         &hb, 0, nullptr, 0, nullptr);
    check(vkEndCommandBuffer(cb), "end");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    check(vkCreateFence(g.dev, &fci, nullptr, &fence), "fence");

    // ---- run every input, in order, and compare every logit
    printf("%s on %s: %ld layers, %d lanes, %ld inputs of %ld words, %ld outputs\n",
           args.net.c_str(), g.name.c_str(), last_layer + 1, P, n_img, in_words, n_out);
    const int64_t *logits = (const int64_t *)b_log.map;
    long bad = 0, bad_logits = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (long i = 0; i < n_img; i++) {
        for (long w = 0; w < in_words; w++) {
            uint32_t lw[16];
            lanes(il[i * in_words + w], P, lw);
            for (int j = 0; j < P; j++) bufs[(w & (A - 1)) * P + j] = sext8(lw[j]);
        }
        st[0] = i < (long)tl.size() ? (int32_t)bits(tl[i], 0, 12) : 0;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        check(vkQueueSubmit(g.queue, 1, &si, fence), "submit");
        check(vkWaitForFences(g.dev, 1, &fence, VK_TRUE, UINT64_MAX), "wait");
        vkResetFences(g.dev, 1, &fence);
        long wrong = 0;
        for (long k = 0; k < n_out; k++) {
            int64_t want = (int32_t)(uint32_t)bits(gl[i * n_out + k], 0, 32);
            if (logits[k] != want) {
                if (!bad && !wrong)
                    printf("input %ld: logit %ld is %lld, golden %lld\n", i, k,
                           (long long)logits[k], (long long)want);
                wrong++;
            }
        }
        bad += wrong != 0;
        bad_logits += wrong;
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("%ld inputs, %ld logits: %ld inputs and %ld logits differ from the golden model\n",
           n_img, n_img * n_out, bad, bad_logits);
    printf("%.3f s, %.3f ms per input\n", s, n_img ? 1e3 * s / n_img : 0.0);
    printf("RESULT: %s\n", bad || !n_img ? "FAIL" : "PASS");
    return bad || !n_img ? 1 : 0;
}
