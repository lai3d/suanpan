# Survey: what a shared-wafer run of this chip costs, and how long it takes

[中文版](tapeout.zh-CN.md)

Surveyed 2026-12-11. Prices, dates and conditions come from the pages listed
under Sources and change without notice; check them again before paying or
applying. Nothing has been paid and nothing has been handed in.

## The short answer

| | ChipFoundry chipIgnite | ECOS on ICsprout 55 nm |
|---|---|---|
| Process | SkyWater 130 nm (SKY130) | ICsprout 55 nm |
| Price | $14,950 for one project | free for open-source projects that are accepted |
| What comes back | 100 QFN parts, 10 of them on M.2 cards, one evaluation board | packaged chips for a digital design; how many is not stated, a board is not mentioned |
| From today to parts | 327 days on the next shuttle's plan (2027-11-03), likely more | unknown: no run is open for applications |
| Who may use it | anyone who pays | the one public call (2025) asked for code free of other people's rights that can be published |
| State of our design | laid out, their precheck passes, upload waits for a deposit | not ported: another process, another memory macro, another flow |
| May the chip be sold | yes | no: the PDK forbids commercial production |

The owner's decision on 2026-12-11: pay nothing for now. The design is to be
verified on the next FPGA board first (see [boards.md](boards.md)).

## ChipFoundry chipIgnite

ChipFoundry runs the SKY130 shuttle that Efabless ran before. A project is a
block of 2,920 × 3,520 µm (10.28 mm²) inside their Caravel frame, which
brings the pads, a management processor and the package. The README's
section "The same chip in a shuttle's frame" describes our layout for it.

**Price** (their commercial terms, last updated 2025-11-13):

- $14,950 for one project: fabrication on one shuttle, 100 QFN parts (or bare
  dies), 10 of the 100 assembled on M.2 cards, a standard evaluation board,
  and a test framework with firmware.
- Taxes and customs duties are not included and are the customer's.
- 50 more bare dies cost $3,000. Design review and premium support cost
  extra; no price is given.
- Discounts for educational institutions and for several designs are decided
  case by case. Nothing is written for private persons or open-source
  projects.

**Payments:**

| Payment | Amount | Due | Returned? |
|---|---|---|---|
| Reservation deposit | $500 | at reservation | never; it counts towards the price |
| First payment | $7,225 (half of the remaining $14,450) | 60 days before the shuttle's deadline | yes, if cancelled before the commitment deadline |
| Final payment | $7,225 | 14 days before the deadline | the same; afterwards it can move to a later shuttle for a $500 fee |

A shuttle runs only with enough customers. If it does not, ChipFoundry may
move or cancel it; the customer then gets everything back except the deposit,
or moves to the next shuttle.

**Schedule** (their shuttle status page, read 2026-12-11):

| Shuttle | Commit | Tapeout | Shipped to customers | Tapeout to shipping |
|---|---|---|---|---|
| CI2509 | 2025-07-29 | 2025-09-12 | 2026-05-19 | 249 days, actual |
| CI2511 | 2025-10-18 | 2025-12-15 | 2026-06-26 | 193 days, actual |
| CI2609 | 2026-08-05 | 2026-09-21 | 2027-04-02, projected | 193 days |
| CI2705 | 2027-03-20, projected | 2027-05-19, projected | 2027-11-03, projected | 168 days |
| CI2709 | 2027-07-24, projected | 2027-09-22, projected | 2028-03-08, projected | 168 days |
| CI2712 | 2027-10-09, projected | 2027-12-08, projected | 2028-05-24, projected | 168 days |

CI2705 is the only shuttle the new-project form offers today. Its plan gives
parts 327 days from now. The two shuttles that have delivered took 193 and
249 days from tapeout, not the 168 the plans assume (the terms say "about
5 months after the submission deadline"), so the end of 2027 or early 2028 is
the safer expectation.

**Where our project stands:**

- The layout passes all 15 checks of their precheck, run on this machine
  (`asic/precheck.sh`).
- A draft project exists on their platform: digital, Caravel, QFN64, the
  seven signals on pads 8 to 14, no shuttle chosen.
- The upload is refused until the deposit is paid. So $500, which is not
  returned, is the price of the next step; the remaining $14,450 can still be
  withdrawn until the commitment deadline (2027-03-20 for CI2705).
- Still to do before a real tapeout: a simulation inside the whole Caravel,
  and a hold margin above the present 0.04 ns.

## ECOS on ICsprout 55 nm

The ECOS team (the people behind "One Student One Chip") runs shuttles on the
55 nm process of ICsprout (浙江创芯), whose PDK is published under Apache 2.0.

**Cost and conditions.** In the one public call (2025-09-01) the team set an
area aside for free tapeouts of community projects. The conditions then:

- The code may be one's own or based on open-source projects, must be free of
  other people's rights, and must be publishable as open source. suanpan
  meets this.
- At most 100,000 instances after synthesis with Yosys on this PDK. Our
  SKY130 layout has 74,353 cells without taps and fill; the number on 55 nm
  has not been measured.
- Either hand in RTL and let the team do the layout, or do the layout oneself
  with their support.
- Digital designs came back as packaged chips. The number of chips is not
  stated and a board is not mentioned.

**Schedule.** No run is open for applications, and no date for the next call
is published.

| Run | State on 2026-12-09 |
|---|---|
| Run 0 | complete; its chips were packaged by mid-July 2026 and several work |
| Run 1 | delivered |
| Run 2 (ECOS-ICS55-2512, 44 designs) | handed in; no date for the chips |

The 2025 call asked for code by 2025-10-31 and planned the tapeout for
mid-December 2025; chips were packaged in mid-July 2026. If those belong to
the same run, which the pages do not say, that is about seven months from
tapeout to packaged chips and nine from the code.

**Memories.** The 2025 call said the PDK's SRAM was still being developed.
Since then an online SRAM compiler exists: synchronous, single port, up to
640 kbit, 2 to 160 bits wide, with a write mask for each bit. The team wrote
on 2026-09-22 that all foundry IP except the DDR PHY has been validated on
silicon. Our four memories are eight blocks of 1,024 words by 32 bits, single
port, with a write enable for each bit, which is within those limits. The
macros are generated on their site, which asks for an account; a cost is not
stated. Whether a community project may use them in a free run is not stated
either.

**What stands in the way:**

- The PDK is marked a preview and forbids commercial production. It is for
  teaching, research and small test runs.
- The design has to be ported: other cells, another memory macro
  (`asic/sram_sp_cf.sv` is for ChipFoundry's), other pads, a new floorplan.
- The PDK's rule decks for DRC and LVS are in Calibre's format. None for
  KLayout, Magic or Netgen is listed, so the checks our flow runs itself on
  SKY130 could not be run by us.
- Their flow is Yosys, iEDA and KLayout (ECOS Studio); ours is LibreLane.
  Whether theirs is required is not stated.

**Contact:** `ecos-all@ict.ac.cn`; shuttles are listed on
`factory.openecos.com`, which shows them only after signing in.

## Others, looked at briefly

- **IHP SG13G2 (130 nm, Germany).** Open PDK with shuttles for open-source
  designs, which must be published on GitHub. A talk at the Free Silicon
  Conference in July 2026 names €7,300 per mm² normally, €2,800 per mm² for a
  dedicated open-source run with at least 90 mm² of customers, and €1,000 per
  mm² for one run that IHP's own projects subsidised. Our chip with its own
  pads is 7.145 mm² on SKY130; its area on this process, and whether a
  suitable memory macro exists, were not checked.
- **Tiny Tapeout.** Sells small tiles on shared chips (the IHP 26b shuttle
  has 240 of them on 3.6 × 5.0 mm). A tile is far too small for 0.59 mm² of
  cells and eight memory macros. The price was not looked up.
- **JLC (嘉立创).** Makes boards, not chips: PCB prototypes, some of them
  free. Useful for a test board once chips exist.
- **One Student One Chip.** Free tapeout for students in China who finish its
  course, with the processor they build in it. It does not take other
  designs.

## What would decide it

- **Is the chip meant to be sold or shown?** Only the ChipFoundry route
  allows selling. For a demonstration either will do.
- **Is $14,950 plus taxes acceptable?** If not, ECOS is the one route found
  that costs nothing, and it has no open call.
- **Does suanpan fit ECOS's limit?** A synthesis on the 55 nm PDK (one to two
  session hours, no layout) would answer whether it is under 100,000
  instances and how fast it runs.
- **When is the next ECOS run, and may a private open-source project
  apply?** Only the team can say; an e-mail costs nothing.
- **Does the design work on the next FPGA board?** The owner's condition for
  paying anything.

## Sources

Read 2026-12-11.

- [chipIgnite commercial terms](https://chipfoundry.io/commercial-terms)
- [ChipFoundry shuttle status](https://platform.chipfoundry.io/status)
- [ECOS: results of the first 55 nm shuttle (2026-09-22)](https://openecos.com/en/news/20260922_1st_55nm_tapeout_results/)
- [ECOS: talk at SZOSS 2026 (2026-12-09)](https://openecos.com/en/news/20261209_szoss_2026/)
- [ECOS at JLC's Spark conference (2026-09-26)](https://openecos.com/en/news/20260926_jlc_spark_conference_highlights/)
- [ECOS: the ICsprout 55 nm PDK is released (2025-10-20)](https://openecos.com/news/20251020_icsprout55_pdk_release/)
- [The 2025 call for tapeout applications, as reposted](https://uid-225.npoall.com/news/itemid-181829.html)
- [icsprout55-pdk](https://github.com/openecos-projects/icsprout55-pdk) and its [documentation](https://icsprout55-pdk.readthedocs.io/en/latest/)
- [ECOS Factory: SRAM compiler](https://factory.openecos.com/ip/sram)
- [IHP: open PDK and open-silicon MPW (Free Silicon Conference 2026)](https://wiki.f-si.org/images/archive/a/a7/20260706081948!IHP_openPDK_and_open-silicon_MPW-_Pushing_Open-Source_EDA_tools_to_productive_chip_design.pdf)
- [Tiny Tapeout IHP 26b](https://github.com/TinyTapeout/tinytapeout-ihp-26b-foundry-submission)
