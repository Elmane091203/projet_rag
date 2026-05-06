"""
================================================================
 PROJET RAG — Générateur de Corpus Synthétique Expert 5G/Télécom
================================================================
Génère ~60 documents texte couvrant tous les sous-domaines 5G
nécessaires pour un benchmark RAG complet et réaliste.
"""

from pathlib import Path
import json
from datetime import datetime

BASE = Path("data/raw")
BASE.mkdir(parents=True, exist_ok=True)

DOCS = {}

# ────────────────────────────────────────────────────────────────
# CATÉGORIE 1 : ARCHITECTURE 5G (10 docs)
# ────────────────────────────────────────────────────────────────

DOCS["architecture/5GS_overall_architecture.txt"] = """
TITLE: 5G System (5GS) Overall Architecture — 3GPP TS 23.501
SOURCE: Based on 3GPP TS 23.501 Release 16
DOMAIN: 5G Core Network Architecture
════════════════════════════════════════════════════════════════

1. OVERVIEW

The 5G System architecture (5GS) is defined in 3GPP Technical Specification TS 23.501.
It introduces a service-based architecture (SBA) where network functions (NFs) interact
via standardized RESTful APIs over HTTP/2 using JSON or CBOR encoding.

The architecture separates the Control Plane (CP) from the User Plane (UP) at all
levels, enabling independent scaling and optimization.

2. REFERENCE ARCHITECTURE COMPONENTS

Control Plane Network Functions:
- AMF (Access and Mobility Management Function): Single entry point for UE
  connection. Handles NAS signaling, registration, authentication forwarding,
  location tracking. Interfaces: N1 (UE), N2 (RAN), N8 (UDM), N11 (SMF),
  N12 (AUSF), N15 (PCF), N22 (NSSF)

- SMF (Session Management Function): Manages PDU sessions end-to-end.
  Selects and controls UPF, assigns IP addresses, enforces QoS policy.
  Interfaces: N4 (UPF), N7 (PCF), N10 (UDM), N11 (AMF)

- PCF (Policy Control Function): Provides unified policy framework.
  Defines PCC (Policy and Charging Control) rules. Interfaces: N5 (AF),
  N7 (SMF), N15 (AMF), N36 (NWDAF)

- UDM (Unified Data Management): Subscriber data repository.
  Handles authentication data, subscription profiles, SUPI management.
  Interfaces: N8 (AMF), N10 (SMF), N13 (AUSF)

- AUSF (Authentication Server Function): Authenticates UEs using
  5G-AKA or EAP-AKA'. Interface: N12 (AMF), N13 (UDM)

- NRF (Network Repository Function): Service discovery and registration.
  All NFs register their profiles and query for other NFs.

- NSSF (Network Slice Selection Function): Selects Network Slice Instance
  based on UE's Requested NSSAI, subscribed NSSAI, and operator policy.

- NEF (Network Exposure Function): Exposes 5GC capabilities to external
  applications securely via Nnef API.

- AF (Application Function): External or operator application interacting
  with 5GC (e.g., IMS, V2X application server).

- NWDAF (Network Data Analytics Function): Collects and analyzes network
  data, provides analytics to other NFs for optimization.

3. USER PLANE

- UPF (User Plane Function): Packet routing and forwarding, QoS marking,
  traffic usage reporting, downlink packet buffering, DL data notification.
  Acts as PDU Session Anchor (PSA) for external connectivity.
  Multiple UPFs can be chained (Uplink Classifier, Branching Point).

4. SERVICE-BASED INTERFACES (SBI)

All CP NFs expose their services on a flat Service-Based Interface:
- Namf, Nsmf, Npcf, Nudm, Nausf, Nnrf, Nnssf, Nnef, Nnwdaf
- Transport: HTTP/2 over TLS (mandatory in production)
- Discovery: via NRF using OAuth 2.0 tokens
- Format: OpenAPI 3.0 specifications published by 3GPP

5. N2 AND N3 REFERENCE POINTS

N2 (AMF ↔ NG-RAN): NGAP protocol — session management, handover, paging
N3 (UPF ↔ NG-RAN): GTP-U encapsulation — user data tunnels

6. PROTOCOL STACK (User Plane)
UE → gNB: NR PDCP / RLC / MAC / PHY (Uu interface)
gNB → UPF: GTP-U / UDP / IP (N3 interface)
UPF → Internet: IP routing

7. KEY IMPROVEMENTS OVER 4G EPC
- No Home Subscriber Server (HBS) → split into UDM + AUSF + UDR
- No MME → split into AMF + SMF
- No S-GW/P-GW → unified UPF
- HTTP/2 APIs replace Diameter/GTP-C signaling
- SUPI protection via SUCI (home network public key encryption)
- Support for Non-3GPP access (Wi-Fi, wireline)
"""

DOCS["architecture/AMF_deep_dive.txt"] = """
TITLE: AMF — Access and Mobility Management Function: Technical Deep Dive
SOURCE: 3GPP TS 23.501, TS 23.502, TS 29.518
DOMAIN: 5G Core Network Functions
════════════════════════════════════════════════════════════════

1. ROLE AND RESPONSIBILITIES

The AMF is the primary control plane node that UEs interact with. It is responsible for:
a) UE Registration Management: initial registration, mobility registration,
   periodic registration, deregistration
b) Connection Management: CM-IDLE ↔ CM-CONNECTED state transitions
c) Reachability Management: paging in CM-IDLE, downlink data notification
d) Mobility Management: handovers, tracking area management, location tracking
e) Transport of Session Management (SM) messages between UE and SMF
f) Security Anchor Function (SEAF): derives KSEAF from AUSF

2. UE STATES

CM-IDLE: UE has no NAS signaling connection. AMF knows UE's tracking area.
         AMF triggers paging when DL data arrives.
CM-CONNECTED: Active NAS connection. AMF knows exact cell.

RM-REGISTERED: UE registered and reachable.
RM-DEREGISTERED: UE not registered (power-off or explicit deregistration).

3. REGISTRATION PROCEDURE (Simplified)

Step 1: UE sends Registration Request (NAS) containing SUCI or 5G-GUTI,
        Requested NSSAI, UE capabilities, TAI.
Step 2: gNB selects AMF via N2 NGAP Initial UE Message.
Step 3: AMF invokes AUSF (Nausf_UEAuthentication) → authentication.
Step 4: AMF invokes UDM (Nudm_SDM_Get) → subscription data retrieval.
Step 5: NSSF consulted if slice selection needed.
Step 6: PCF invoked for AM (Access and Mobility) policy.
Step 7: AMF sends Registration Accept with 5G-GUTI, TAI list, NSSAI.

4. 5G-GUTI STRUCTURE

5G-GUTI = MCC + MNC + AMF Region ID (8 bits) + AMF Set ID (10 bits)
          + AMF Pointer (6 bits) + 5G-TMSI (32 bits)
Total: 80 bits. Refreshed at each registration to prevent tracking.

5. HANDOVER TYPES INVOLVING AMF

Xn-based HO (intra-AMF): gNB-to-gNB direct, AMF not in data path.
N2-based HO (inter-AMF): AMF-AMF coordination via Namf_Communication.
Inter-PLMN HO: involves SEPP for security.

6. AMF SCALING AND REDUNDANCY

AMF Set: group of AMFs sharing same AMF Set ID (load sharing).
AMF Region: geographic grouping of AMF Sets.
Stateless AMF: UE context stored in UDR/external storage → hot standby.

7. PAGING PROCEDURE

Trigger: UPF receives DL data for UE in CM-IDLE → N4 DDN to SMF → N11 to AMF.
AMF pages all cells in UE's registered TA list via N2 NGAP Paging message.
Upon UE response: Service Request procedure → CM-CONNECTED restoration.
"""

DOCS["architecture/SMF_UPF_session_management.txt"] = """
TITLE: SMF and UPF — PDU Session Management in 5G
SOURCE: 3GPP TS 23.501, TS 23.502, TS 29.244 (PFCP)
DOMAIN: 5G Session Management
════════════════════════════════════════════════════════════════

1. PDU SESSION CONCEPT

A PDU Session is the logical connection between a UE and a Data Network (DN).
Types: IPv4, IPv6, IPv4v6, Ethernet, Unstructured.
Each PDU Session has: PDU Session ID, DNN (Data Network Name), S-NSSAI,
QoS Flows, QFI (QoS Flow Identifier).

2. PDU SESSION ESTABLISHMENT PROCEDURE

1. UE → AMF: PDU Session Establishment Request (NAS SM, DNN, S-NSSAI)
2. AMF → SMF: Nsmf_PDUSession_CreateSMContext (selects SMF via NRF)
3. SMF → UDM: Nudm_SDM_Get (SM subscription data)
4. SMF → PCF: Npcf_SMPolicyControl_Create (PCC rules)
5. SMF → UPF: N4 PFCP Session Establishment (forwarding rules)
6. SMF → AMF: N1N2MessageTransfer (NAS PDU Session Accept + N2 SM info)
7. AMF → gNB: PDU Session Resource Setup (N2, includes UPF N3 TEID)
8. gNB → UE: RRC Reconfiguration + PDU Session Establishment Accept

3. PFCP PROTOCOL (SMF ↔ UPF)

PFCP (Packet Forwarding Control Protocol) is the N4 interface protocol.
Key PFCP session rules:
- PDR (Packet Detection Rule): match condition for incoming packets
- FAR (Forwarding Action Rule): what to do with matched packets
- QER (QoS Enforcement Rule): enforce GBR/MBR bitrates
- URR (Usage Reporting Rule): traffic measurement and reporting
- BAR (Buffering Action Rule): buffer DL data for idle UEs

4. MULTI-UPF TOPOLOGY

Uplink Classifier (ULCL): Routes traffic from single PDU session to
multiple DNs based on traffic descriptor (IP prefix, port).

IPv6 Multi-Homing: UE gets multiple IPv6 prefixes, each anchored at
different UPF/PSA (PDU Session Anchor).

Local Breakout: UPF deployed close to UE (edge) for low latency.
Traffic routed locally without traversing central UPF.

5. QoS ARCHITECTURE

QoS Flow: finest granularity for QoS. Identified by QFI (6 bits).
GBR QoS Flows: guaranteed bit rate. Used for voice, video conferencing.
Non-GBR flows: best effort. Used for data.
Default QoS Flow: always present in PDU session (QFI=1 typically).

5QI (5G QoS Identifier): pre-defined QoS characteristics table (3GPP TS 23.501)
- 5QI=1: Conversational Voice (100ms max delay, 99.9% reliability)
- 5QI=2: Conversational Video (150ms, 99.9%)
- 5QI=5: IMS Signaling (100ms, 99.999%)
- 5QI=80: Low latency eMBB (10ms, 10^-6)
- 5QI=82: Discrete Automation (10ms, 10^-4)
- 5QI=83: Electricity Distribution (25ms, 10^-4)

6. IP ADDRESS MANAGEMENT
SMF assigns IP addresses to UEs from configured IP pools.
Uses DHCPv4/DHCPv6 relay or acts as DHCP server.
IPv6 prefix delegation via Router Advertisement.
"""

DOCS["architecture/network_slicing_architecture.txt"] = """
TITLE: 5G Network Slicing — Complete Technical Reference
SOURCE: 3GPP TS 23.501, TS 28.530-28.533, ETSI GS NFV
DOMAIN: 5G Network Slicing
════════════════════════════════════════════════════════════════

1. NETWORK SLICE CONCEPT

A Network Slice (NS) is a logical network that provides specific network
capabilities and characteristics. It spans the entire 5G system: RAN, Core, Transport.
Multiple slices share the same physical infrastructure via virtualization.

2. SLICE TYPES AND S-NSSAI

S-NSSAI (Single Network Slice Selection Assistance Information):
  - SST (Slice/Service Type): 8 bits
    * 1 = eMBB (enhanced Mobile Broadband)
    * 2 = URLLC (Ultra Reliable Low Latency Comm.)
    * 3 = MIoT (Massive IoT)
    * 4 = V2X (Vehicle to Everything)
    * 5-127 = Operator-specific
  - SD (Slice Differentiator): 24 bits, optional, further differentiates slices

NSSAI: Set of S-NSSAIs. Max 8 per UE.

3. SLICE LIFECYCLE (3GPP TS 28.530)

Phase 1 — Preparation:
  * Define Network Slice Template (NST) in NSMF
  * Specify NSSubnet templates for RAN-NSST, CN-NSST, TN-NSST
  * Allocate resources: compute (vCPU, RAM), storage, spectrum (PRBs)

Phase 2 — Commissioning:
  * Instantiate Network Slice Instance (NSI)
  * Create/Reuse Network Slice Subnet Instances (NSSI):
    - RAN NSSI: radio resources, cell configuration
    - CN NSSI: NF instances (AMF set, SMF, UPF pool)
    - TN NSSI: transport path with SLA

Phase 3 — Operation:
  * Activate slice → UEs can use it
  * Monitor KPIs: throughput, latency, availability per slice
  * Auto-scale NF instances based on load (Kubernetes HPA)
  * Update/modify slice parameters online

Phase 4 — Decommissioning:
  * Migrate UE sessions to other slices if needed
  * Release NF instances and resources
  * Archive slice usage statistics

4. SLICE SELECTION PROCEDURE (NSSF)

1. UE includes Requested NSSAI in Registration Request
2. AMF invokes NSSF if slice selection needed: Nnssf_NSSelection_Get
3. NSSF compares Requested NSSAI with Subscribed NSSAI (from UDM)
4. NSSF returns: Allowed NSSAI, Configured NSSAI, target AMF Set/NRF
5. AMF assigns Allowed NSSAI to UE

5. RAN SLICING

At gNB level, slice-aware scheduler:
  * Allocates Physical Resource Blocks (PRBs) per slice
  * Maximum PRB quota: prevents one slice monopolizing spectrum
  * Minimum PRB quota: guarantees SLA even under load
  * Xn Interface: slice-aware for load balancing between gNBs

6. ISOLATION LEVELS

Shared slices: NFs and resources shared (eMBB users, cost-efficient)
Dedicated slices: Dedicated NF instances (URLLC, critical IoT)
Hybrid: Shared RAN, dedicated Core (common enterprise deployment)

7. SLICE KPI MONITORING (MDAS/NWDAF)
Per-slice metrics collected:
  * DL/UL throughput, PRB utilization
  * Average/P95 latency, jitter
  * Connection success rate, handover success
  * UE count, active PDU sessions
  * Service availability (99.99% target for critical slices)
"""

DOCS["architecture/5G_handover_procedures.txt"] = """
TITLE: 5G Handover Procedures — Intra/Inter gNB, Inter-AMF, Inter-PLMN
SOURCE: 3GPP TS 38.300, TS 23.502
DOMAIN: 5G Mobility Management
════════════════════════════════════════════════════════════════

1. HANDOVER OVERVIEW

Handover (HO) in 5G NR ensures service continuity as UE moves between cells.
Two main categories:
A) Intra-5GS: within the same 5GC
B) Inter-system: 5G ↔ LTE (EPS Fallback, SRVCC)

5G HO Triggers:
  * A3 event: neighbor cell RSRP/RSRQ exceeds serving by offset
  * A5 event: serving below threshold1 AND neighbor above threshold2
  * B1 event: inter-RAT neighbor above threshold
  * Time-to-Trigger (TTR): 40-5120ms to avoid ping-pong

2. XN-BASED HANDOVER (Intra-AMF, preferred)

Precondition: Xn interface exists between source and target gNB.

Step 1 — Preparation:
  * UE sends Measurement Report → Source gNB triggers HO
  * Source gNB → Target gNB: Xn HO Request (UE context, QoS, security)
  * Target gNB allocates resources → Xn HO Request Acknowledge (C-RNTI)

Step 2 — Execution:
  * Source gNB → UE: RRC Reconfiguration (target cell config, random access params)
  * UE performs RA in target cell → RRC Reconfiguration Complete
  * Target gNB → Source gNB: SN Status Transfer (PDCP SN, HFN)
  * Source gNB forwards buffered DL data to Target gNB via Xn

Step 3 — Completion:
  * Target gNB → AMF: N2 Path Switch Request (new gNB-specific TEID)
  * AMF → SMF → UPF: path update, new N3 tunnel established
  * AMF → Target gNB: Path Switch Acknowledge
  * Target gNB → Source gNB: UE Context Release

HO Interruption Time: <0ms (data forwarded via Xn)
Typical HO execution: 10-50ms total

3. N2-BASED HANDOVER (Inter-AMF or No Xn)

Used when: no Xn interface, or target belongs to different AMF.

Step 1 — Preparation:
  * Source gNB → Source AMF: Handover Required (N2 NGAP)
  * Source AMF → Target AMF: Namf_Communication_CreateUEContext
  * Target AMF → Target gNB: Handover Request (NGAP)
  * Target gNB → Target AMF: HO Request Acknowledge
  * Target AMF → Source AMF: UE Context Create Response
  * Source AMF → Source gNB: Handover Command (NGAP) → forwarded to UE

Step 2 — Execution: UE random access in target cell

Step 3 — Completion:
  * Target gNB → Target AMF: HO Notify
  * N2 Release: source path torn down
  * UPF path switch: N4 update to target gNB N3 TEID

4. CONDITIONAL HANDOVER (CHO) — Release 16

UE stores HO configuration for multiple candidate cells.
Executes HO autonomously when trigger condition met (no network roundtrip).
Reduces HO failure rate in high-speed scenarios.

5. DUAL ACTIVE PROTOCOL STACK (DAPS) — Release 16

Maintains connection to both source and target during execution.
Zero-interruption handover (0ms data interruption).
Requires UE to decode two cells simultaneously.

6. LTE ↔ NR HANDOVER (EPS Fallback)

When 5G coverage unavailable, VoNR calls fall back to VoLTE:
  * AMF triggers handover to EPC (N26 interface or implicit)
  * IMS session continues on LTE
  * Reconnects to 5G when coverage restored
"""

DOCS["architecture/non_standalone_vs_standalone.txt"] = """
TITLE: 5G NSA vs SA — Deployment Options and Migration Path
SOURCE: 3GPP TR 38.801, TS 38.300
DOMAIN: 5G Deployment Strategies
════════════════════════════════════════════════════════════════

1. NON-STANDALONE (NSA) — OPTION 3x (EN-DC)

Architecture: 5G NR radio + 4G LTE core (EPC)
Master Node: LTE eNB (eMaster Node, MN)
Secondary Node: 5G NR gNB (SN)
Core: EPC (MME, S-GW, P-GW)

E-UTRA NR Dual Connectivity (EN-DC):
  * LTE provides control plane anchor
  * NR provides additional user plane capacity
  * UE connected to both LTE and NR simultaneously
  * LTE: signaling + coverage guarantee
  * NR: high throughput boost

Advantages:
  ✔ Fast deployment (reuses 4G core investment)
  ✔ Coverage guarantee via LTE
  ✔ Higher throughput vs 4G-only
  ✔ Lower CAPEX initially

Limitations:
  ✗ Cannot exploit 5GC features (slicing, URLLC, MEC)
  ✗ 5G KPIs limited by 4G core capabilities
  ✗ Latency limited by 4G core (~10-20ms)
  ✗ Two-radio power consumption

2. STANDALONE (SA) — OPTION 2

Architecture: 5G NR radio + 5G Core (5GC)
Full 5G architecture: AMF, SMF, UPF, PCF, UDM, etc.
Native support for: network slicing, URLLC, MEC, service-based architecture.

Advantages:
  ✔ Full 5G feature set unlocked
  ✔ URLLC latency: 1ms air interface
  ✔ Network slicing operational
  ✔ Edge computing (UPF at edge)
  ✔ Improved security (SUCI, unified auth)
  ✔ Independent scaling of NFs

Limitations:
  ✗ Higher deployment cost (new 5GC infrastructure)
  ✗ Coverage initially limited to 5G footprint
  ✗ Requires 5G SIM (USIM with 5G credentials)

3. OTHER OPTIONS

Option 5: NR radio + EPC (rare, 5G radio without 5G core)
Option 7: NR radio + 5GC as secondary, LTE as primary (NE-DC)
Option 4: NR as master + LTE as secondary (NR-DC), 5GC

4. MIGRATION PATH (Typical Operator Journey)

Phase 1 (Year 1-2): Deploy NSA (Option 3x) for coverage and throughput
  * Use existing 4G spectrum + new 3.5GHz NR
  * Focus: eMBB, smartphone use cases

Phase 2 (Year 2-4): Parallel SA deployment
  * Build 5GC alongside EPC
  * Enable SA for enterprise/private networks first

Phase 3 (Year 4+): Full SA nationwide
  * Phase out EPC (LTE anchor remains for coverage)
  * Enable URLLC, slicing, V2X at scale

5. UE REQUIREMENTS

NSA UEs: Cat-M1/M2, NR SA-capable, dual connectivity
SA UEs: Must support N1 interface (NAS 5G), 5G USIM
Standalone-only UEs: Cannot fallback to LTE (coverage risk)

6. SPECTRUM STRATEGY
NSA: Anchor in 1.8/2.1/2.6GHz LTE + NR at 3.5GHz
SA mid-band: 3.4-3.8GHz primary 5G band (globally)
SA mmWave: 26/28GHz for dense urban hotspots
SA low-band: 700/900MHz for rural/indoor coverage
"""

# ────────────────────────────────────────────────────────────────
# CATÉGORIE 2 : COUCHE PHYSIQUE ET RADIO (10 docs)
# ────────────────────────────────────────────────────────────────

DOCS["radio/OFDM_NR_numerology.txt"] = """
TITLE: 5G NR OFDM and Flexible Numerology — Physical Layer Fundamentals
SOURCE: 3GPP TS 38.211, TS 38.213
DOMAIN: 5G Physical Layer
════════════════════════════════════════════════════════════════

1. OFDM IN 5G NR

5G NR uses CP-OFDM (Cyclic Prefix OFDM) for both Downlink and Uplink.
Unlike LTE which used SC-FDMA for UL, NR uses CP-OFDM for UL too,
simplifying receiver design and enabling flexible MU-MIMO.

DFT-s-OFDM (Single Carrier) is available optionally in UL for coverage
enhancement (lower PAPR than OFDM).

2. FLEXIBLE NUMEROLOGY (μ parameter)

Subcarrier Spacing (SCS) = 15 × 2^μ kHz

┌────┬────────┬────────────┬─────────────────────────────────────┐
│ μ  │ SCS    │ Slot dur.  │ Use case                            │
├────┼────────┼────────────┼─────────────────────────────────────┤
│ 0  │ 15 kHz │ 1 ms       │ Sub-1GHz FDD coverage               │
│ 1  │ 30 kHz │ 0.5 ms     │ Sub-6GHz primary (3.5GHz bands)     │
│ 2  │ 60 kHz │ 0.25 ms    │ Sub-6GHz + FR2 low latency          │
│ 3  │ 120kHz │ 0.125ms    │ FR2 mmWave data                     │
│ 4  │ 240kHz │ 0.0625ms   │ FR2 reference signals only          │
└────┴────────┴────────────┴─────────────────────────────────────┘

Within one slot: 14 OFDM symbols (normal CP) or 12 symbols (extended CP)

3. FRAME STRUCTURE

Radio Frame: 10 ms total
SubFrame: 1 ms (= 10 per frame, same as LTE)
Slot: 14 symbols (duration depends on μ)
Mini-slot: 2, 4, or 7 symbols (for low latency URLLC scheduling)

Slots per subframe: 2^μ
  μ=0: 1 slot/sf → 10 slots/frame
  μ=1: 2 slots/sf → 20 slots/frame
  μ=3: 8 slots/sf → 80 slots/frame

4. CYCLIC PREFIX

Normal CP: ~4.7μs (15kHz), ~2.3μs (30kHz) — standard deployment
Extended CP: only for μ=2 (60kHz), large cells with high delay spread

CP must exceed maximum excess delay in channel (multipath spread):
  Indoor: 100-200ns → Normal CP sufficient
  Urban macro: 1-5μs → Normal CP sufficient
  Very large cells: up to 20μs → Extended CP needed

5. RESOURCE GRID

Resource Element (RE): 1 subcarrier × 1 OFDM symbol
Resource Block (RB): 12 consecutive subcarriers (180 kHz at 15kHz SCS)

Bandwidth options (FR1): 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 90, 100 MHz
Maximum RBs (100MHz, 30kHz SCS): 273 RBs × 12 = 3276 subcarriers

6. PEAK THROUGHPUT CALCULATION

DL Peak Rate = Ncc × Nrbmax × 12 × Nsym × Q × R × Nlayers / Tslot

Where:
  Ncc = number of component carriers (up to 16 for NR CA)
  Nrbmax = max RBs (273 for 100MHz/30kHz)
  12 = subcarriers per RB
  Nsym = 12 (data symbols per slot, excluding DMRS etc.)
  Q = modulation order (8 for 256QAM)
  R = max code rate (948/1024 ≈ 0.926)
  Nlayers = MIMO layers (up to 8 in spec, 4 typical)
  Tslot = slot duration (0.5ms for 30kHz)

Example: 100MHz, 256QAM, 4 layers, 30kHz SCS
= 273 × 12 × 12 × 8 × 0.926 × 4 / 0.0005
≈ 3.9 Gbps (theoretical single-carrier DL)
"""

DOCS["radio/massive_MIMO_beamforming.txt"] = """
TITLE: Massive MIMO and Beamforming in 5G NR
SOURCE: 3GPP TS 38.214, TS 38.211, IEEE Publications
DOMAIN: 5G Antenna Technology
════════════════════════════════════════════════════════════════

1. MASSIVE MIMO CONCEPT

Massive MIMO uses antenna arrays with large numbers of elements (32 to 512+)
at the base station to serve multiple UEs simultaneously via spatial multiplexing.
This is a key capacity driver for 5G, especially at 3.5GHz.

Typical gNB antenna configurations:
  32T32R: 32 transmit, 32 receive chains (mid-range)
  64T64R: Standard massive MIMO for 3.5GHz deployment
  128T128R: High-end, maximum spatial multiplexing
  AAS (Active Antenna System): all-digital, per-element processing

2. BEAMFORMING TYPES

2.1 Analog Beamforming
  - Single RF chain, phase shifters per antenna element
  - Forms one beam at a time (single user)
  - Low cost, high power efficiency
  - Main use: mmWave (FR2) where digital is too costly

2.2 Digital Beamforming
  - Dedicated RF chain per antenna element
  - Fully flexible: independent beams per element
  - Enables MU-MIMO: multiple simultaneous beams to different UEs
  - High cost (DAC/ADC per chain)
  - Practical for sub-6GHz (32-64 elements)

2.3 Hybrid Beamforming
  - Combines analog phase shifters + digital processing
  - Groups of elements share one RF chain (subarray)
  - Balance between cost and flexibility
  - Standard approach for FR2 mmWave

3. BEAM MANAGEMENT (3GPP TS 38.213)

SSB (SS/PBCH Block): 5G sync signal, transmitted in multiple beam directions.
  - Up to 64 SSBs per SSB burst (FR2)
  - UE measures RSRP per SSB → reports best beam
  - Used for initial access and beam recovery

CSI-RS: Channel State Information Reference Signals
  - Used for beam refinement and tracking
  - NZP-CSI-RS: Non-Zero Power (for measurements)
  - ZP-CSI-RS: Zero Power (interference measurement)

Beam Management Procedures:
  P1: Cell-level beam selection (SSB based)
  P2: Beam refinement within sector (CSI-RS based)
  P3: Beam tracking (fine adjustment per scheduling)

4. MU-MIMO (Multi-User MIMO)

Simultaneous transmission to multiple UEs using same RBs:
  - Exploits spatial separation between UE locations
  - Requires accurate CSI (Channel State Information)
  - Type I CSI: quantized PMI feedback (standard)
  - Type II CSI: enhanced feedback for better MU-MIMO pairing
  - Potential capacity gain: Nlayers × single-user rate

Scheduling constraint: paired UEs must have sufficiently different
channel directions (low spatial correlation). Typically measured by:
  Spatial correlation < 0.7 for good MU-MIMO pairing

5. LINK BUDGET IMPROVEMENT

Array Gain (receive): 10·log10(N) dB passive, up to N for active arrays
  Example: 64-element array → ~18 dB passive array gain

Typical gains vs 4G single-antenna:
  Downlink coverage: +3-6 dB (wider coverage or higher MCS)
  Capacity (urban): 3-5× improvement via spatial reuse

6. CODEBOOK STRUCTURE (3GPP TS 38.214)

Rank 1-8 PMI (Precoding Matrix Indicator) codebooks for CSI feedback.
Type I single-panel: simplified codebook for commercial deployments.
Type II: high-resolution, requires more feedback bits (Release 15/16).
Type II Port Selection: further enhancement for massive MIMO (Release 16).
"""

DOCS["radio/5G_frequency_bands.txt"] = """
TITLE: 5G NR Frequency Bands and Spectrum — FR1 and FR2
SOURCE: 3GPP TS 38.101-1 (FR1), TS 38.101-2 (FR2)
DOMAIN: 5G Spectrum and Frequency Planning
════════════════════════════════════════════════════════════════

1. FREQUENCY RANGES

FR1: 410 MHz – 7.125 GHz (sub-6GHz)
  - Good propagation, building penetration
  - Suitable for wide-area coverage
  - Max bandwidth per carrier: 100 MHz

FR2: 24.25 GHz – 52.6 GHz (mmWave)
  - High bandwidth (up to 400 MHz per carrier)
  - Short range (100-200m), poor penetration
  - Line-of-sight or near-LOS required
  - Ultra-high throughput: >10 Gbps

FR2-2 (Release 17): 52.6 GHz – 71 GHz (upper mmWave)

2. KEY 5G NR BANDS (FR1)

┌──────┬────────────────────────────┬──────────┬──────────────────────┐
│ Band │ Frequency (MHz)            │ Duplex   │ Region/Use           │
├──────┼────────────────────────────┼──────────┼──────────────────────┤
│ n1   │ 1920-1980 / 2110-2170      │ FDD      │ Global (refarmed 3G) │
│ n3   │ 1710-1785 / 1805-1880      │ FDD      │ Global (1800MHz)     │
│ n5   │ 824-849 / 869-894          │ FDD      │ Americas 850MHz      │
│ n7   │ 2500-2570 / 2620-2690      │ FDD      │ Global (2.6GHz)      │
│ n20  │ 832-862 / 791-821          │ FDD      │ Europe 800MHz        │
│ n28  │ 703-748 / 758-803          │ FDD      │ Asia-Pacific 700MHz  │
│ n38  │ 2570-2620                  │ TDD      │ Europe TDD 2.6GHz    │
│ n41  │ 2496-2690                  │ TDD      │ US, China mid-band   │
│ n77  │ 3300-4200                  │ TDD      │ Global primary 5G    │
│ n78  │ 3300-3800                  │ TDD      │ Europe/Asia primary  │
│ n79  │ 4400-5000                  │ TDD      │ China, Japan         │
│ n258 │ 24250-27500                │ TDD      │ mmWave 26GHz         │
└──────┴────────────────────────────┴──────────┴──────────────────────┘

3. BAND n78 (3.5GHz) — PRIMARY GLOBAL 5G BAND

Frequency: 3300-3800 MHz (Europe), 3400-3600 MHz (most deployments)
Bandwidth: up to 100 MHz per operator
TDD frame structure: flexible (e.g., 7:2:1 DL:special:UL slots)
Massive MIMO: 64T64R standard

Advantages:
  ✔ Good balance of coverage and capacity
  ✔ 100 MHz per operator available in most markets
  ✔ Mature ecosystem (large variety of UEs)
  ✔ Massive MIMO economical at 3.5GHz

Coverage vs LTE 1800MHz: approximately 30-50% cell range reduction
Required densification: additional small cells in indoor/dense urban

4. MMWAVE BANDS (FR2)

n257 (US): 27.5-28.35 GHz → Fixed Wireless Access, stadium, transport hubs
n258 (Global): 24.25-27.5 GHz → Urban hotspots, enterprise indoor
n260 (US): 37-40 GHz
n261 (US): 27.5-28.35 GHz

mmWave deployment model:
  Outdoor: lamp post-mounted nodes, 50-150m spacing
  Indoor: ceiling-mounted access points, ~20m spacing
  O2I (Outdoor to Indoor): challenging (wall loss 20-30 dB at 28GHz)

5. SPECTRUM SHARING

Dynamic Spectrum Sharing (DSS): LTE and NR share same carrier
  - Avoids need to reframe LTE spectrum immediately
  - NR RBs allocated dynamically, LTE occupies remainder
  - Lower NR throughput vs dedicated spectrum
  - Used for early 5G coverage rollout on 2.1GHz etc.

Unlicensed NR (NR-U, Release 16):
  - NR in 5GHz, 6GHz unlicensed bands
  - LBT (Listen Before Talk) required
  - Complements licensed NR (LAA-like for 5G)
"""

DOCS["radio/channel_coding_modulation.txt"] = """
TITLE: 5G NR Channel Coding, Modulation and Link Adaptation
SOURCE: 3GPP TS 38.212, TS 38.214
DOMAIN: 5G Physical Layer — Coding and Modulation
════════════════════════════════════════════════════════════════

1. CHANNEL CODING IN 5G NR

5G NR uses two types of error correcting codes, replacing LTE's Turbo codes:

1.1 LDPC (Low-Density Parity-Check) — Data Channels
  Used for: PDSCH (DL data), PUSCH (UL data)
  Properties:
    - Near Shannon limit performance for large block sizes
    - Excellent throughput at high SNR
    - Efficient hardware implementation (pipelined decoding)
    - Two base graphs: BG1 (large blocks, ≥3840 bits), BG2 (small blocks)
    - Rate matching via puncturing/shortening/repetition
    - Incremental Redundancy HARQ: each retransmission adds new parity bits

1.2 Polar Codes — Control Channels
  Used for: PDCCH (DL control), PUCCH (UL control), PBCH (broadcast)
  Properties:
    - Theoretically optimal for short block lengths
    - Proven to achieve channel capacity with successive cancellation decoding
    - SCL (Successive Cancellation List) decoding with CRC: practical performance
    - List size L=8 with 24-bit CRC gives excellent BLER vs complexity tradeoff

2. MODULATION SCHEMES

┌──────────────┬──────────┬────────────────────────────────────────┐
│ Modulation   │ Bits/sym │ Use case                               │
├──────────────┼──────────┼────────────────────────────────────────┤
│ BPSK (π/2)   │ 1        │ Very low SNR, reference signals        │
│ QPSK         │ 2        │ Coverage edge, PBCH/PDCCH              │
│ 16QAM        │ 4        │ Medium SNR, cell edge data             │
│ 64QAM        │ 6        │ Good SNR, standard data                │
│ 256QAM       │ 8        │ High SNR, peak throughput (Release 15) │
│ 1024QAM      │ 10       │ Very high SNR, FR1 (Release 17)        │
└──────────────┴──────────┴────────────────────────────────────────┘

3. LINK ADAPTATION (AMC — Adaptive Modulation and Coding)

Process:
  1. UE measures CQI (Channel Quality Indicator) based on CSI-RS or DMRS
  2. UE reports CQI (0-15 scale) to gNB → indicates sustainable MCS
  3. gNB schedules UE with MCS (Modulation and Coding Scheme) from CQI
  4. HARQ feedback: ACK/NACK → outer loop adjustment
  5. Outer Loop Link Adaptation (OLLA): adjusts CQI offset to meet 10% BLER target

MCS Table (3GPP 38.214, Table 5.1.3.1-1):
  MCS 0: QPSK, R=120/1024 → low throughput, robust
  MCS 16: 64QAM, R=666/1024 → medium-high
  MCS 27: 256QAM, R=948/1024 → maximum (spectral efficiency ~7.4 bps/Hz)

4. HARQ (Hybrid ARQ)

Combines FEC (Forward Error Correction) and ARQ (Automatic Repeat reQuest).
Process time (Round Trip Time): minimum 8 slots (μ=1, 30kHz SCS)
  → ~4ms minimum HARQ RTT

HARQ types:
  Chase Combining (CC): repeat identical coded bits
  Incremental Redundancy (IR): transmit different redundancy versions (RV0→1→2→3)
  IR provides ~2-3 dB gain over CC at same code rate

Max HARQ retransmissions: configurable (typically 4)
HARQ processes: up to 16 parallel (allows pipelining, avoids stall)

5. CARRIER AGGREGATION (CA)

Combine up to 16 Component Carriers (CCs) for peak throughput.
Intra-band contiguous CA: adjacent carriers in same band
Intra-band non-contiguous: gaps between carriers in same band
Inter-band CA: different frequency bands simultaneously (e.g., n78 + n1)

Most common commercial: 2CC inter-band (3.5GHz + 1.8GHz)
  → Near-doubles user throughput in mid-band deployments
"""

DOCS["radio/5G_NR_reference_signals.txt"] = """
TITLE: 5G NR Reference Signals — SSB, CSI-RS, DMRS, SRS, PTRS
SOURCE: 3GPP TS 38.211, TS 38.213, TS 38.214
DOMAIN: 5G Physical Layer — Reference Signals
════════════════════════════════════════════════════════════════

1. SS/PBCH BLOCK (SSB)

Function: Synchronization, cell selection, initial access, beam management
Composition:
  - PSS (Primary Synchronization Signal): ZC sequence, cell group detection
  - SSS (Secondary Synchronization Signal): M-sequence, PCI detection
  - PBCH (Physical Broadcast Channel): MIB (Master Information Block)
  - DMRS for PBCH

SSB periodicity: 5, 10, 20, 40, 80, 160 ms (default 20ms)
Max SSBs per burst (beam sweep):
  FR1 (sub-3GHz): 4 SSBs → 4 beam directions
  FR1 (3-7.125GHz): 8 SSBs
  FR2 (mmWave): 64 SSBs → fine-grained beam sweep

SSB occupies: 4 OFDM symbols × 240 subcarriers = 20 RBs

2. CHANNEL STATE INFORMATION RS (CSI-RS)

Function: Channel estimation for beamforming, beam management, CSI acquisition
Types:
  NZP-CSI-RS: Active power, for channel measurement
  ZP-CSI-RS: Zero power, for interference measurement (IMR)
  CSI-IM (Interference Measurement): UE measures interference

Configuration: 1, 2, 4, 8, 12, 16, 24, 32 ports (antenna ports)
Periodicity: 5-640 slots, or aperiodic (triggered by DCI)
Overhead: 0.5-2% of resources (configurable to minimize waste)

3. DEMODULATION RS (DMRS)

Function: Channel estimation for data/control demodulation
Locations:
  PDSCH DMRS: symbols 2, 3, 11 (front-loaded, Type A) or flexible (Type B)
  PUSCH DMRS: front-loaded (position 0 or 2)
  PBCH DMRS: within SSB
  PDCCH DMRS: within CORESET (Control Resource Set)

DMRS ports: up to 8 for PDSCH (one per MIMO layer)
Overhead: ~7-14% of REs depending on configuration

4. SOUNDING RS (SRS) — Uplink

Function: UL channel sounding for:
  - UL channel estimation (AMC)
  - DL reciprocity-based beamforming (TDD)
  - Antenna port switching / multi-TRP

Configuration: 1, 2, 4 antenna ports
Bandwidth: configurable (partial or full bandwidth)
Periodicity: 1-2560 slots, or aperiodic (DCI triggered)

TDD Reciprocity: gNB estimates DL channel from UL SRS →
used for downlink precoder selection in massive MIMO without UE feedback

5. PHASE TRACKING RS (PTRS) — mmWave

Function: Phase Noise Compensation (critical at mmWave frequencies)
  - High-frequency oscillators have significant phase noise
  - PTRS tracks and corrects common phase error (CPE)

Density: configurable (1 RE per 2-4 subcarriers in frequency,
         every OFDM symbol in time for severe phase noise)
Enable condition: only when UE reports high scheduled MCS (≥ MCS16)
  and high SCS (≥ 60kHz)
"""

DOCS["radio/5G_link_budget_coverage.txt"] = """
TITLE: 5G NR Link Budget and Coverage Planning
SOURCE: 3GPP TR 38.901, TR 38.913, Industry Planning Guidelines
DOMAIN: 5G Radio Planning
════════════════════════════════════════════════════════════════

1. LINK BUDGET FUNDAMENTALS

Maximum Coupling Loss (MCL) determines coverage.
MCL = EIRP (dBm) - Receiver Sensitivity (dBm)

Receiver Sensitivity = -174 dBm/Hz + 10·log10(BW) + NF + SNRmin

For 5G NR PDSCH (example, 30kHz SCS, 100MHz, 4 layers, QPSK R=0.19):
  SNRmin ≈ -4 dB (QPSK at 1% BLER edge)
  BW = 100 MHz → 10log10(100e6) = 80 dB
  NF (UE) = 9 dB
  Sensitivity = -174 + 80 + 9 + (-4) = -89 dBm

2. EIRP CALCULATION (gNB Downlink)

EIRP = Tx Power + Antenna Gain - Cable Loss - Connector Loss

Typical macro gNB (3.5GHz, 64T64R):
  Total Tx Power: 46 dBm (40W per antenna port × 8 = 320W? No)
  → 200W per sector = 53 dBm total across all ports
  → Per-port: 53 - 10log10(64) = 53 - 18 = 35 dBm/port
  Antenna beamforming gain: 24 dBi (passive array gain + directive gain)
  EIRP per beam: 35 + 24 = 59 dBm (794W EIRP limit ETSI)

3. PATH LOSS MODELS (3GPP TR 38.901)

UMa (Urban Macro, 3.5GHz, NLoS):
  PL = 32.4 + 20·log10(f) + 30·log10(d3D)   [dB]
  where f in GHz, d in meters
  At d=500m: PL = 32.4 + 20·log10(3.5) + 30·log10(500) ≈ 130 dB

UMa (LoS):
  PL = 32.4 + 21·log10(d3D) + 20·log10(f)  [dB]
  At d=500m: PL ≈ 118 dB

mmWave (UMi, 28GHz, LoS):
  PL = 32.4 + 21·log10(d) + 20·log10(28) ≈ 121 dB at 100m

4. COVERAGE RADII (TYPICAL VALUES)

Sub-6GHz Macro (3.5GHz, 64T64R, 100MHz):
  Dense Urban (indoor users): 200-400m ISD
  Urban Outdoor: 400-700m ISD
  Suburban: 700-1500m ISD

mmWave (28GHz):
  Dense outdoor: 50-150m
  Indoor (ceiling AP): 10-30m
  O2I: Very limited (20-30 dB wall loss)

Coverage Improvement Techniques:
  Uplink: UE power boosting (26 dBm), SUL (Supplementary Uplink at 700MHz)
  Downlink: Multi-TRP, massive MIMO gain, higher order CA

5. INDOOR COVERAGE (IMT-2020 REQUIREMENT)

80% indoor coverage of buildings with 5G.
Strategies:
  Passive DAS (Distributed Antenna System): fiber + passive splitters
  Active DAS (ORAN or proprietary): fiber + active antenna units
  Small cells / Femtocells: dedicated indoor 5G nodes
  O2I Coverage: depends on building class (glass, concrete, heavy concrete)

O2I penetration loss (3GPP TR 38.901):
  Ordinary buildings: 20-25 dB at 3.5GHz
  Thermopane glass (modern): 3-4 dB
  Infrared reflective glass: up to 40 dB at 3.5GHz
"""

# ────────────────────────────────────────────────────────────────
# CATÉGORIE 3 : PROTOCOLES ET STANDARDS (8 docs)
# ────────────────────────────────────────────────────────────────

DOCS["protocols/NAS_protocol_5G.txt"] = """
TITLE: 5G NAS (Non-Access Stratum) Protocol — Registration, Authentication, SM
SOURCE: 3GPP TS 24.501
DOMAIN: 5G NAS Protocol
════════════════════════════════════════════════════════════════

1. NAS OVERVIEW

NAS (Non-Access Stratum) is the highest protocol layer in the radio interface.
It carries signaling between UE and AMF (Mobility Management) or UE and SMF
(Session Management, transported by AMF).

NAS message structure:
  - Extended Protocol Discriminator (EPD): 5GS MM or 5GS SM
  - Security Header Type: Plain / Integrity Protected / Ciphered
  - NAS Message Type: specific message identifier
  - Information Elements (IEs): TLV encoded

5G NAS security:
  Integrity: 128-NIA1 (SNOW), 128-NIA2 (AES-CMAC), 128-NIA3 (ZUC-EIA3)
  Ciphering: 128-NEA1 (SNOW), 128-NEA2 (AES-CTR), 128-NEA3 (ZUC-EEA3)
  Keys: KNASint, KNASenc derived from KAMF

2. REGISTRATION TYPES

Initial Registration: First access in RM-DEREGISTERED state
Mobility Registration Update: UE moves to new Tracking Area
Periodic Registration Update: Keep-alive (T3512 timer expiry, default 54 min)
Emergency Registration: Access without valid subscription

3. REGISTRATION PROCEDURE DETAIL

UE → gNB → AMF: Registration Request
  IEs: SUCI or 5G-GUTI, Registration Type, Last Visited TAI, NSSAI,
       UE Security Capability, UE Network Capability, PDU Session Status

AMF authentication flow → AMF NAS Security Mode Command (Ciphering/Integrity algos)
→ UE NAS Security Mode Complete
AMF → UE: Registration Accept
  IEs: 5G-GUTI (new), TAI List, Allowed NSSAI, T3512, MICO mode allowed

UE: Registration Complete (acknowledges new GUTI)

4. PDU SESSION MANAGEMENT MESSAGES

PDU Session Establishment Request (UE → AMF → SMF):
  IEs: PDU Session Type (IPv4/v6/Ethernet), SSC Mode (1/2/3), DNN,
       SNSSAI, Always-on PDU session requested, SM PDU DN Request Container

PDU Session Establishment Accept (SMF → AMF → UE):
  IEs: PDU Session Type, IP Address, QoS Rules, QoS Flow Descriptions,
       Session AMBR, PDU Session ID, S-NSSAI

5. SERVICE REQUEST PROCEDURE

Trigger: UE has UL data to send while in CM-IDLE.
Steps:
  1. UE → gNB: RRC Resume Request (if RRC inactive) or Setup
  2. UE → AMF: Service Request (NAS, includes Security context)
  3. AMF → gNB: Initial Context Setup (or UE Context Modification)
  4. PDU session resources re-established
  5. UE: CM-CONNECTED, UL/DL data flows

Trigger (DL data): AMF pages UE → UE responds with Service Request

6. 5G-SM-INFORMATION IN PDU SESSION

SSC Mode (Session and Service Continuity):
  SSC Mode 1: IP address preserved, anchor UPF fixed
  SSC Mode 2: New PDU session established before old is released (different anchor)
  SSC Mode 3: Old session maintained until new established (MPTCP-like)
"""

DOCS["protocols/3GPP_release_roadmap.txt"] = """
TITLE: 3GPP Release Roadmap — 5G Feature Evolution (Rel-15 to Rel-18)
SOURCE: 3GPP Official Documentation, TR 21.915, TR 21.916, TR 21.917
DOMAIN: 5G Standards Evolution
════════════════════════════════════════════════════════════════

1. RELEASE 15 (December 2017 Stage 3, June 2018 ASN.1)

"First 5G NR Phase 1"
Radio: First 5G NR specifications (TS 38.xxx series)
  - FR1 FDD and TDD, FR2 mmWave specifications
  - Beamforming, massive MIMO, 256QAM DL
  - NSA Option 3x (EN-DC, 5G NR + LTE anchor)
  - SA Option 2 (full 5G standalone)

Core: 5GC architecture defined
  - Service-Based Architecture (SBA)
  - Network Slicing (basic), basic eMBB, URLLC, mMTC
  - 5G security: SUCI, 5G-AKA, EAP-AKA'

2. RELEASE 16 (June 2020)

"5G Phase 2 — Feature Completeness"
Radio enhancements:
  - URLLC enhanced (IIoT and URLLC, TS 22.104)
  - Conditional Handover (CHO) for reliability
  - NR Unlicensed (NR-U): operation in 5GHz/6GHz bands
  - V2X (PC5 sidelink): direct UE-to-UE for automotive
  - IAB (Integrated Access and Backhaul): NR for wireless backhauling
  - MIMO enhancements (Type II CSI, multi-TRP)
  - Downlink Multi-TRP transmission diversity

Core/System:
  - 5G LAN-type service (private networks)
  - Edge Computing enhancements (LADN)
  - Network Data Analytics (NWDAF)
  - Secondary RAT reporting improvements

3. RELEASE 17 (June 2022)

"5G Expansion — New Use Cases"
Radio:
  - NR in new bands (52.6-71 GHz: FR2-2)
  - NR for RedCap (Reduced Capability): IoT, wearables
  - Coverage enhancements (PUSCH repetitions, MSG3/MSG4 enhancements)
  - NTN (Non-Terrestrial Networks): satellite NR specification
  - 1024QAM: higher order modulation for FR1
  - Multi-SIM enhancements

Positioning:
  - High-accuracy positioning (<1m for industrial use)
  - RAT-independent positioning

Core:
  - Service-based roaming (SBR) model
  - Enhanced network slicing with admission control
  - Ambient IoT study (passive IoT)

4. RELEASE 18 (5G-Advanced, 2024)

"5G-Advanced — AI/ML Integration"
Key themes:
  - AI/ML for air interface (channel estimation, beam management, CSI feedback)
  - XR (Extended Reality): AR/VR QoS, split rendering
  - Sidelink enhancements: relay, URLLC over PC5
  - Uplink enhancements: coherent JT (Joint Transmission)
  - Energy Efficiency: power saving, green networks
  - NTN: LEO/GEO mobility enhancements
  - RedCap enhancements

5. TOWARDS 6G (IMT-2030)

ITU-R IMT-2030 Framework (2023):
  Usage scenarios:
  - Immersive communication (holographic, haptic)
  - Hyper-reliable and low-latency
  - Massive communication (>10M devices/km²)
  - Ubiquitous connectivity (terrestrial + non-terrestrial)
  - AI and communication integration
  - Sensing and communication convergence

Key targets vs 5G:
  Peak rate: 1 Tbps
  Latency: 0.1ms (air interface)
  Reliability: 10^-7 (vs 10^-5 for 5G URLLC)
  Frequency range: up to 300 GHz (THz communications)

3GPP 6G Study expected: 2025-2026 (Release 20+)
"""

DOCS["protocols/LTE_5G_interworking.txt"] = """
TITLE: LTE and 5G NR Interworking — EPS Fallback, SRVCC, N26 Interface
SOURCE: 3GPP TS 23.502, TS 23.401, TS 24.301
DOMAIN: 4G-5G Interworking
════════════════════════════════════════════════════════════════

1. INTERWORKING SCENARIOS

5G networks must interwork with LTE/EPC for:
  a) Coverage continuity (when UE moves out of 5G coverage)
  b) Voice calls (EPS Fallback for VoNR → VoLTE)
  c) Legacy devices (non-5G UEs)
  d) Gradual migration from 4G to 5G

2. N26 INTERFACE

N26 connects AMF (5GC) with MME (EPC) for seamless mobility.
Based on modified GTPv2 protocol (S10-like).

With N26: Context Transfer during HO
  - PDU Sessions → EPS Bearers mapping
  - Security context transfer
  - GUTI reallocation (5G-GUTI ↔ EPS GUTI)
  - Transparent to UE (no re-registration needed)

Without N26: Re-Registration on HO
  - UE must perform new EPS/5GS Attach upon RAT change
  - Longer interruption (>1s)
  - Used by operators without full N26 deployment

3. 5GS TO EPS HANDOVER (With N26)

Scenario: UE in 5G SA moves to LTE coverage

1. gNB triggers N2 HO Required → AMF
2. AMF → MME: Forward Relocation Request (N26, 5G context)
3. MME → eNB: Handover Request
4. eNB responds: HO Request Acknowledge
5. MME → AMF: Forward Relocation Response
6. AMF → gNB: Handover Command → forwarded to UE
7. UE → eNB: Handover Complete
8. MME → S-GW/P-GW: Create Session (EPS bearers from 5G QoS flows)
9. Data path: now through EPC (S-GW, P-GW)
10. MME → AMF: Relocation Complete → AMF releases 5G resources

4. EPS FALLBACK FOR VOICE (VoNR → VoLTE)

Trigger: UE in 5G attempts to make voice call via IMS.
If gNB/network does not support VoNR locally:
  1. SMF/P-CSCF detects no IMS QoS in 5G PDU session
  2. AMF triggers 5GS→EPS HO (same as above)
  3. UE moves to LTE → establishes VoLTE call via IMS
  4. After call: returns to 5G (if coverage available)

EPS Fallback conditions:
  - Network configured for EPS FB (no VoNR deployment yet)
  - UE enters poor 5G coverage during call setup
  - PDU Session for IMS cannot meet URLLC requirements

5. DUAL REGISTRATION (5G + LTE)

UE registered simultaneously in both 5GS and EPS:
  - Maintains two independent contexts
  - Used for NSA: LTE for control, NR for data
  - Emergency services: always reachable on LTE

6. UE CAPABILITIES AND INTERWORKING

UEs must advertise:
  - S1 mode supported: can connect to 4G EPC
  - N1 mode supported: can connect to 5GC
  Both bits may be set in UE capabilities

Network selection priority (PLMN/RAT selection):
  Operator configurable (EFHPPLMN, OPL, FPLMN lists)
  5G preferred when available and UE supports it
"""

DOCS["protocols/QoS_5G_framework.txt"] = """
TITLE: 5G QoS Framework — QoS Flows, 5QI, AMBR, GBR/Non-GBR
SOURCE: 3GPP TS 23.501 Section 5.7, TS 23.503
DOMAIN: 5G Quality of Service
════════════════════════════════════════════════════════════════

1. QOS HIERARCHY IN 5G

PDU Session → QoS Flows → DRBs (Data Radio Bearers)

PDU Session AMBR (Aggregate Maximum Bit Rate):
  - Per-PDU-session bandwidth cap
  - Enforced by UPF (downlink) and UE (uplink)
  - Example: 100 Mbps AMBR for eMBB PDU session

UE-AMBR:
  - Per-UE aggregate across all non-GBR flows
  - Set by subscription (UDM)

2. QoS FLOW

Finest granularity for QoS treatment.
Identified by: QFI (QoS Flow Identifier, 6 bits: 0-63)
Characteristics defined by QoS Profile containing:
  - 5QI: pre-defined QoS characteristic
  - Allocation and Retention Priority (ARP)
  - For GBR flows: GFBR (Guaranteed Flow Bit Rate), MFBR
  - For GBR flows: Notification Control, Maximum Packet Loss Rate

3. QoS FLOWS AND DRBs

QoS Flow to DRB mapping (NAS QoS rules):
  Multiple QoS flows can be multiplexed on one DRB
  Reflective QoS: UE mirrors DL QoS rule to UL automatically

QoS Rule: specifies packet filter (IP 5-tuple) → QFI mapping

4. 5QI TABLE (3GPP TS 23.501 Table 5.7.4-1)

┌──────┬──────────┬──────────┬─────────┬──────────────────────────┐
│ 5QI  │ Resource │ Priority │Delay(ms)│ Example Service          │
├──────┼──────────┼──────────┼─────────┼──────────────────────────┤
│ 1    │ GBR      │ 20       │ 100     │ Conversational Voice     │
│ 2    │ GBR      │ 40       │ 150     │ Conversational Video     │
│ 3    │ GBR      │ 30       │ 50      │ Real Time Gaming         │
│ 4    │ GBR      │ 50       │ 300     │ Non-Conv Video (buffered)│
│ 5    │ Non-GBR  │ 10       │ 100     │ IMS Signaling            │
│ 6    │ Non-GBR  │ 60       │ 300     │ Video (TCP-based)        │
│ 7    │ Non-GBR  │ 70       │ 100     │ Voice, Video, Gaming     │
│ 8    │ Non-GBR  │ 80       │ 300     │ Video (TCP-based)        │
│ 9    │ Non-GBR  │ 90       │ 300     │ Default bearer (internet)│
│ 69   │ Non-GBR  │ 5        │ 60      │ Mission Critical Push-to-│
│ 70   │ Non-GBR  │ 55       │ 200     │ Mission Critical Data    │
│ 79   │ Non-GBR  │ 65       │ 50      │ V2X messages             │
│ 80   │ Non-GBR  │ 68       │ 10      │ Low Latency eMBB         │
│ 82   │ GBR-URLL │ 19       │ 10      │ Discrete Automation      │
│ 83   │ GBR-URLL │ 22       │ 10      │ Electricity Distribution │
│ 84   │ GBR-URLL │ 24       │ 30      │ Intelligent Transport    │
│ 85   │ GBR-URLL │ 21       │ 5       │ Remote Driving Control   │
└──────┴──────────┴──────────┴─────────┴──────────────────────────┘

5. POLICY AND CHARGING CONTROL (PCC)

PCF provides PCC Rules to SMF:
  - Service data flow (SDF) filters
  - QoS parameters (5QI, ARP, GBR)
  - Charging parameters (online/offline)
  - Gating control (allow/block traffic)

Dynamic PCC: AF (e.g., IMS P-CSCF) triggers QoS modification
  during call setup → PCF pushes updated PCC rules to SMF in real-time.

6. URLLC QoS REQUIREMENTS

Latency budget breakdown (1ms air interface target):
  PHY processing: 0.2ms
  HARQ RTT: 0.4ms
  Scheduling: 0.2ms
  Queue: 0.1ms
  → Total: <1ms air interface

E2E latency (1ms AI + transport + server) target: 5-20ms typical
"""

# ────────────────────────────────────────────────────────────────
# CATÉGORIE 4 : SÉCURITÉ 5G (5 docs)
# ────────────────────────────────────────────────────────────────

DOCS["security/5G_authentication_5GAKA.txt"] = """
TITLE: 5G-AKA Authentication — Detailed Protocol Flow and Key Hierarchy
SOURCE: 3GPP TS 33.501, TS 33.102
DOMAIN: 5G Security and Authentication
════════════════════════════════════════════════════════════════

1. OVERVIEW

5G Authentication and Key Agreement (5G-AKA) is the primary authentication
mechanism in 5G. It is derived from EPS-AKA (4G) with critical enhancements.

Key improvements over 4G EPS-AKA:
  a) SUPI protection: SUPI never sent in clear → SUCI used
  b) Home control: AUSF verifies authentication from home network side
  c) Binding to serving network: prevents fake base station MitM attacks
  d) SEAF contribution to key derivation

2. SUBSCRIPTION IDENTIFIERS

SUPI (Subscription Permanent Identifier): private, never sent OTA
  Format: IMSI (MCC+MNC+MSIN, 15 digits) or NAI
  Only revealed to home network (AUSF/UDM)

SUCI (Subscription Concealed Identifier): sent over the air
  SUPI encrypted with home network public key
  Scheme: ECIES (Elliptic Curve Integrated Encryption Scheme)
  Curve: X25519 or NIST P-256
  UE uses HN (Home Network) public key embedded in USIM

GUTI (Globally Unique Temporary ID): 5G-GUTI used after first registration
  Refreshed at each new registration to prevent tracking

3. 5G-AKA PROCEDURE

Pre-condition: UE registered, AMF has SUCI.

1. AMF → AUSF: Nausf_UEAuthentication_Authenticate Request (SUCI, SNID)
2. AUSF → UDM: Nudm_UEAuthentication_Get (SUCI)
3. UDM: decrypts SUCI → SUPI, generates Authentication Vector (AV)
   AV = (RAND, AUTN, XRES*, KAUSF)
   AUTN = SQN⊕AK || AMF || MAC (proves network authenticity)
   XRES* = HMAC-SHA256(CK||IK, "5G AKA" || SNID || RAND || XRES)

4. UDM → AUSF: returns RAND, AUTN, XRES*, KAUSF
5. AUSF stores XRES*, computes HXRES* = HMAC-SHA256(XRES*, RAND)
6. AUSF → AMF: RAND, AUTN, HXRES*
7. AMF → UE: Authentication Request (RAND, AUTN) — via NAS

8. UE verifies AUTN:
   - Derives CK, IK from RAND and K (on USIM)
   - Verifies MAC, checks SQN freshness
   - Computes RES* = HMAC-SHA256(CK||IK, "5G AKA" || SNID || RAND || RES)
   - KAUSF = HMAC-SHA256(CK||IK, "5G AKA" || SNN || SQN⊕AK)

9. UE → AMF: Authentication Response (RES*)
10. AMF computes HRES* = HMAC-SHA256(RES*, RAND), compares with HXRES*
    → If match: AMF considers authentication successful (local check)
11. AMF → AUSF: Authentication Confirmation (RES*)
12. AUSF: compares RES* with XRES* → Home verification
    → If match: AUSF sends KSEAF to AMF
    → KSEAF = HMAC-SHA256(KAUSF, "KSEAF" || SNID)

4. KEY HIERARCHY (after 5G-AKA)

KAUSF → KSEAF → KAMF → {KNASenc, KNASint, KgNB}
                    ↓
              KgNB → {KRRCenc, KRRCint, KUPenc, KUPint}
                    (RRC: Radio Resource Control)
                    (UP: User Plane)

Horizontal key derivation (HKD): same AMF, new KeNB per cell
Vertical key derivation (HO): new KgNB derived for target cell
"""

DOCS["security/5G_network_security_threats.txt"] = """
TITLE: 5G Security Threats, Vulnerabilities and Mitigations
SOURCE: ENISA 5G Threat Landscape, 3GPP TR 33.926, GSMA FS.40
DOMAIN: 5G Security Threats
════════════════════════════════════════════════════════════════

1. THREAT LANDSCAPE OVERVIEW

5G security threats span multiple domains:
  A. Radio Access Network threats
  B. Core Network threats
  C. Roaming and Inter-PLMN threats
  D. Management Plane threats
  E. Supply Chain threats

2. RADIO ACCESS NETWORK THREATS

2.1 IMSI/SUPI Catching
  Threat: Rogue gNB or IMSI catcher intercepts unprotected subscriber ID
  Mitigation (5G): SUCI encryption — SUPI never sent in cleartext.
  Residual: SUCI includes Home Network Identifier → PLMN leakage possible

2.2 Downgrade Attacks
  Threat: Force UE to connect to LTE/3G (less secure)
  Mitigation: UE security policies, network reject forged downgrade
  Residual: Some UEs may still accept 2G/3G connections

2.3 Rogue Base Station (RBS)
  Threat: Fake gNB intercepts UE, man-in-the-middle
  Mitigation: Mutual authentication (5G-AKA), gNB authenticated by AMF
  Limitation: Physical layer attacks possible before NAS authentication

2.4 Denial of Service — Radio
  Threat: Jamming, RACH flooding, RRC spam
  Mitigation: Rate limiting at gNB, anomaly detection (NWDAF)
  Residual: Jamming is physical-layer and cannot be fully mitigated

3. CORE NETWORK THREATS

3.1 SBI (Service-Based Interface) Attacks
  Threat: Unauthorized NF accessing Nudm, Nsmf, etc.
  Mitigation: OAuth 2.0 tokens (NRF issues access tokens), TLS mutual auth
  Implementation gap: Some operators disable OAuth for performance

3.2 SMF/UPF Manipulation
  Threat: Unauthorized N4 PFCP modification → traffic redirection
  Mitigation: N4 authentication (certificates), integrity protection

3.3 NRF Poisoning
  Threat: Malicious NF registers false service profiles
  Mitigation: NF registration authentication, certificate-based NF identity

4. INTER-PLMN / ROAMING THREATS

4.1 GTP-C Diameter → PFCP/SBI Attacks
  Legacy 4G roaming uses Diameter/GTP-C which has well-known vulnerabilities.
  5G roaming uses SBI over SEPP (Security Edge Protection Proxy).

4.2 SEPP Protection
  SEPP encrypts inter-PLMN SBI traffic (N32 interface):
  N32-f (Forwarding): authenticated and encrypted
  N32-c (Control): TLS 1.2/1.3 between SEPPs
  Topology hiding: internal NF addresses not exposed to roaming partner

4.3 IPX Intermediary Trust
  Issue: IPX (IP Exchange) operators in roaming path may modify messages
  Mitigation: JOSE (JSON Object Signing and Encryption) per-element signing

5. SLICE SECURITY

Slice isolation failures:
  Threat: Tenant A accesses Tenant B's NF APIs or traffic
  Mitigation:
    - RBAC (Role-Based Access Control) in SBI
    - Dedicated NF instances per slice (not shared)
    - Separate IP addressing per slice in UPF

6. AI/ML SECURITY (5G-Advanced)

As AI/ML integrated into RAN/Core (Rel-18+):
  New threats: Adversarial inputs to channel estimators, model poisoning
  Mitigations: Federated learning with differential privacy, model signing
"""

# ────────────────────────────────────────────────────────────────
# CATÉGORIE 5 : EDGE COMPUTING & IoT (8 docs)
# ────────────────────────────────────────────────────────────────

DOCS["edge_iot/MEC_architecture.txt"] = """
TITLE: Multi-access Edge Computing (MEC) in 5G — ETSI MEC Architecture
SOURCE: ETSI GS MEC 003, ETSI GS MEC 010-2, 3GPP TS 23.501
DOMAIN: 5G Edge Computing
════════════════════════════════════════════════════════════════

1. MEC OVERVIEW

Multi-access Edge Computing (MEC), defined by ETSI ISG MEC, brings computation
and storage resources to the edge of the network (co-located with gNB or
aggregation point). Key drivers:
  - Ultra-low latency (1-10ms end-to-end)
  - Reduced backhaul traffic (local processing)
  - Context-aware services (location, radio conditions)
  - Real-time processing for AR/VR, V2X, Industry 4.0

2. ETSI MEC ARCHITECTURE

MEC Host: Physical/virtual infrastructure at edge location
  - MEC Platform: MEC service management, service registry, traffic rules
  - MEC Applications: Containerized apps on Kubernetes
  - Virtualization Infrastructure: NFVI (CPU, GPU, storage, networking)
  - Data Plane: local GW for traffic steering (UPF integration in 5G)

MEC System Level:
  - MEC Orchestrator (MEO): lifecycle management of MEC applications
  - Operations Support System (OSS): operator management plane
  - Application lifecycle manager

3. 5G INTEGRATION (3GPP UPCLF/LADN)

Local Area Data Network (LADN):
  - PDU Session only accessible in certain geographic area (TA list)
  - UPF anchored at edge (small cell cluster, venue)
  - Applications: stadium streaming, campus productivity

UPF as Local Breakout:
  - Traffic steering: UPF inspects packets → routes locally or centrally
  - Methods: ULCL (Uplink Classifier), IPv6 multi-homing
  - Traffic rules set by SMF via PFCP

AF Influence on Traffic Routing:
  - MEC Application Server registers as AF with 5GC
  - AF → NEF (or direct) → PCF → SMF: request UPF selection
  - SMF selects edge UPF based on UE location and AF request

4. KEY MEC USE CASES

A) Video Analytics for Smart Cities
  - UE (surveillance camera) → edge MEC → AI inference locally
  - Reduces bandwidth vs cloud: 100× compression
  - Latency: <10ms for real-time alerts

B) Vehicle Platooning / V2X
  - RSU (Road Side Unit) → MEC platform → V2V message relay
  - Latency requirement: <5ms
  - 5G PC5 (sidelink) + Uu (MEC) hybrid

C) Cloud Gaming / XR
  - Game render on MEC GPU → compressed video stream to UE
  - Latency budget: 10ms MEC + 5ms radio = 15ms total
  - Requires MEC within ~50km of UE

D) Industrial Automation (Industry 4.0)
  - Robot control loop: actuator → sensor → MEC controller → actuator
  - URLLC: 1ms latency, 99.9999% reliability
  - Dedicated private 5G slice + MEC on factory floor

5. MEC LATENCY ANALYSIS

End-to-end latency with MEC:
  Radio (Uu): 1-4ms
  Fronthaul (O-RU to O-DU): <100μs
  MEC processing: 1-5ms (depends on app)
  Total E2E: 2-10ms

Without MEC (cloud):
  Radio: 1-4ms
  Backhaul to DC: 20-80ms
  Cloud processing: 5-20ms
  Total E2E: 26-104ms

MEC reduces latency by ~10-20× for latency-critical applications.
"""

DOCS["edge_iot/NB_IoT_eMTC.txt"] = """
TITLE: NB-IoT and eMTC (LTE-M) — Narrowband IoT for 5G Era
SOURCE: 3GPP TS 36.300, TS 36.321, TS 45.820, Release 13-17
DOMAIN: IoT Telecommunications
════════════════════════════════════════════════════════════════

1. IoT CATEGORIES IN 3GPP

Category M1 (eMTC / LTE-M):
  Bandwidth: 1.4 MHz (6 RBs)
  Max throughput: 1 Mbps DL, 1 Mbps UL
  Max transmit power: 23 dBm (class 3) or 20 dBm (class 5)
  VoLTE: supported (eMTC voice)
  Mobility: full handover support
  Target: wearables, asset trackers, voice IoT

Category NB1 (NB-IoT):
  Bandwidth: 180 kHz (1 RB)
  Max throughput: ~250 kbps DL, ~250 kbps UL
  Max transmit power: 23 dBm (class 3)
  VoLTE: not supported (data only)
  Mobility: cell reselection (limited, no active HO)
  Target: smart meters, sensors, agriculture, building automation

2. NB-IoT DEPLOYMENT MODES

In-band: NB-IoT occupies 1 PRB within LTE carrier
Guard-band: NB-IoT in LTE guard bands (unused edges)
Standalone: Dedicated NB-IoT carrier (GSM refarming)

Most common: In-band deployment → no new spectrum needed

3. COVERAGE ENHANCEMENT (CE MODE)

Standard coverage: MCL = 144 dB (same as LTE)
CE Mode A: +10 dB → MCL = 154 dB (repetitions: 2-32)
CE Mode B: +20 dB → MCL = 164 dB (repetitions: up to 2048)

164 dB MCL enables:
  - Deep indoor (basement, underground)
  - 10km rural coverage
  - Underground utilities, sewers

Tradeoff: +20 dB coverage → latency increases to seconds-minutes
Acceptable for smart meters: report every 15 min, latency irrelevant

4. POWER CONSUMPTION AND BATTERY LIFE

NB-IoT PSM (Power Saving Mode):
  Device sleeps for hours-days between transmissions
  Active time: <1 second per message
  Sleep current: 1-5 μA

eDRX (Extended Discontinuous Reception):
  UE wakes periodically to check for DL (up to 10490s period = ~3 hours)
  Balance between reachability and power saving

Target battery life: 10 years (AA batteries, 1 message/day)
Achieved in commercial deployments: 8-12 years typical

5. NB-IoT IN 5G SYSTEM

3GPP Release 15: NB-IoT anchored in 5GC possible
3GPP Release 17: NB-IoT/eMTC enhancements for 5G NTN (satellite)

Integration path:
  - NB-IoT continues on LTE radio for years
  - NB-IoT devices connect to 5GC via interworking
  - 5G NR RedCap (Release 17) eventual successor:
    * 1-20 MHz bandwidth, single RX antenna
    * Lower cost than full 5G NR UE
    * Target: industrial sensors, wearables, video surveillance

6. NB-IoT USE CASES AND KPIs

Smart Metering:
  Message size: 50-200 bytes per report
  Frequency: every 15 min to 24 hours
  Battery: 10+ years
  Deployment: In buildings, basement utilities

Smart Agriculture:
  Soil moisture, temperature, GPS location
  1-8 messages/hour
  Solar powered possible (NB-IoT low consumption)

Asset Tracking:
  Geo-location (GPS or network-based: OTDOA, E-CID)
  Tamper detection
  Battery: 2-5 years (daily reports)

Livestock Monitoring:
  Body temperature, movement
  Low data rate, wide area coverage needed
"""

DOCS["edge_iot/V2X_5G_automotive.txt"] = """
TITLE: V2X Communications in 5G — C-V2X, PC5 Sidelink, V2N
SOURCE: 3GPP TS 22.186, TS 23.287, TS 38.885
DOMAIN: 5G Vehicle-to-Everything
════════════════════════════════════════════════════════════════

1. V2X OVERVIEW

V2X (Vehicle-to-Everything) enables vehicles to communicate with:
  V2V: Vehicle-to-Vehicle (collision avoidance, platooning)
  V2I: Vehicle-to-Infrastructure (traffic lights, RSU)
  V2P: Vehicle-to-Pedestrian (cyclist/pedestrian warning)
  V2N: Vehicle-to-Network (cloud services, map updates, HD maps)

Technologies:
  DSRC (Dedicated Short Range Communication): ETSI ITS-G5 / IEEE 802.11p
  C-V2X (Cellular V2X): LTE-V (Mode 3/4) and 5G NR V2X (PC5/Uu)

2. 5G NR V2X (3GPP RELEASE 16)

Sidelink (PC5 interface): Direct V2V without network involvement
  - UE-to-UE communication
  - In coverage: network-assisted resource allocation (Mode 1)
  - Out of coverage: autonomous sensing-based scheduling (Mode 2)
  - Range: 500-1000m (sub-6GHz), 50-200m (mmWave)

Uu interface (V2N): Standard cellular uplink/downlink
  - Backhaul to cloud/MEC for HD maps, traffic management
  - Requires cellular coverage

3. PC5 SIDELINK RESOURCE MANAGEMENT

Mode 1 (Network-Scheduled):
  gNB allocates sidelink resources per vehicle request
  Suitable for urban dense environments
  Lower interference, better resource efficiency
  Requires network coverage (gNB in range)

Mode 2 (Autonomous):
  Vehicles sense channel and select resources independently
  Half-duplex constraint: cannot TX and sense simultaneously
  SCI (Sidelink Control Information): announces upcoming transmissions
  Suitable for highways, no coverage areas

4. QoS REQUIREMENTS BY USE CASE

Basic Safety (BSM, V2V):
  Latency: <10ms
  Reliability: >99.99%
  Payload: ~300 bytes
  Rate: 10 Hz (broadcast)

Cooperative Awareness (CAM):
  Latency: <100ms
  Reliability: >95%
  Range: ~300m

Platooning:
  Latency: <10ms (1ms for direct)
  Range: <100m
  Throughput: ~10 Mbps for high-frequency sensor sharing

Remote Driving:
  Latency: <5ms (round trip to MEC)
  Reliability: >99.999%
  Throughput: ~25 Mbps (HD video uplink)

5. SPECTRUM FOR V2X

ITS Band (EU): 5855-5925 MHz (70 MHz) allocated
C-V2X in ITS band: LTE-V2X/NR-V2X on 5.9 GHz
Licensed spectrum V2N: standard cellular bands

5.9 GHz V2X characteristics:
  Lower frequency than mmWave → better NLOS propagation
  Higher than 3.5GHz → better spatial resolution for ranging
  Multi-path: 300-500ns delay spread in urban intersections

6. COOPERATIVE PERCEPTION

Multiple vehicles share sensor data (lidar, radar, camera):
  Increases effective sensor range beyond line-of-sight
  Requires high throughput sidelink: 10-100 Mbps
  5G NR PC5: up to 100 Mbps sidelink throughput (Release 16)
  AI/ML processing: object fusion at MEC in <10ms
"""

# ────────────────────────────────────────────────────────────────
# CATÉGORIE 6 : RÉSEAUX PRIVÉS ET INDUSTRIE 4.0 (5 docs)
# ────────────────────────────────────────────────────────────────

DOCS["private_5g/private_5G_networks.txt"] = """
TITLE: Private 5G Networks — Architecture, Spectrum and Use Cases
SOURCE: 3GPP TS 22.261, ETSI TR 103.559, Industry Reports
DOMAIN: Private 5G Networks
════════════════════════════════════════════════════════════════

1. PRIVATE NETWORK CONCEPT

A Private 5G Network (PN) provides dedicated 5G coverage for a
specific organization, with tailored QoS, security, and management.

Deployment models:
  a) Standalone Private Network (full 5GC + RAN on-premises)
  b) Sliced Private Network (virtual slice on public network)
  c) Hybrid (local RAN + hosted core by operator)
  d) Public Network Integrated (operator manages, enterprise uses)

2. SPECTRUM OPTIONS

Dedicated licensed spectrum:
  CBRS (3.5-3.7 GHz, US): Three-tier sharing system
    Tier 1: Incumbents (DoD radar) — highest priority
    Tier 2: PAL (Priority Access License) — secondary
    Tier 3: GAA (General Authorized Access) — free, lowest priority
  DECT-2020 NR (1.9 GHz EU): Industrial IoT, short range
  Industrial 5G bands: 3.8-4.2 GHz (Germany BNETZA), 3.7-3.8 GHz (UK)

Shared operator spectrum (MOCN): Network sharing with PLMN

3. DEPLOYMENT ARCHITECTURES

3.1 Full Standalone (On-Premises)
  - gNB(s) + 5GC (AMF, SMF, UPF, PCF, UDM) on factory floor
  - No dependency on public network
  - Maximum control, customization
  - Higher CAPEX, dedicated IT team required
  - Example: BMW, Volkswagen automotive plants

3.2 Operator-Hosted Sliced
  - Physical RAN on-site, but 5GC hosted at operator DC
  - Lower CAPEX, operator SLA
  - Data traffic may leave premises (unless UPF on-site)
  - Example: warehouse management, retail

3.3 Network-in-a-Box
  - Compact all-in-one: gNB + 5GC in single unit
  - Rapid deployment: mining, construction, events
  - Limited scalability

4. INDUSTRY 4.0 USE CASES

Autonomous Mobile Robots (AMR):
  - Warehouse robots → WMS coordination
  - Throughput: 10-50 Mbps per robot
  - Latency: <10ms
  - Reliability: >99.99%
  - 5G advantage: deterministic latency vs Wi-Fi 6

Machine Vision and Quality Control:
  - HD cameras (4K) → edge AI inference
  - Throughput: 10-100 Mbps per camera stream
  - Latency: <50ms for real-time QA feedback

Remote Machine Control (Heavy Machinery):
  - Excavators, cranes controlled remotely
  - Video uplink: 25 Mbps (HD stereoscopic)
  - Control downlink: <5ms latency
  - Safety system: redundant connectivity

Process Monitoring (Sensors/IoT):
  - Temperature, pressure, vibration sensors
  - Low data rate: 1-100 kbps
  - High density: 1000+ sensors/factory floor
  - 5G URLLC/mMTC combination

5. COMPARISON: PRIVATE 5G vs WIFI-6

┌─────────────────┬──────────────────┬──────────────────┐
│ Parameter       │ Private 5G       │ Wi-Fi 6/6E       │
├─────────────────┼──────────────────┼──────────────────┤
│ Latency         │ 1-10ms           │ 5-20ms           │
│ Reliability     │ 99.999%          │ 99-99.9%         │
│ Mobility        │ Full HO support  │ Limited (assoc)  │
│ Interference    │ Licensed managed │ Unlicensed       │
│ Coverage        │ Outdoor/indoor   │ Mainly indoor    │
│ Security        │ SIM-based, 5G-AK │ WPA3 (password)  │
│ Device density  │ >1M/km²          │ Limited          │
│ OPEX            │ Higher           │ Lower            │
│ Certification   │ Required (IMEI)  │ Self-deploy      │
└─────────────────┴──────────────────┴──────────────────┘

5G preferred for: URLLC, outdoor mobility, SIM-based security, scale
Wi-Fi preferred for: office productivity, BYOD, low cost, easy setup
"""

# ────────────────────────────────────────────────────────────────
# CATÉGORIE 7 : GESTION, OPÉRATIONS, KPIs (5 docs)
# ────────────────────────────────────────────────────────────────

DOCS["operations/5G_KPIs_performance.txt"] = """
TITLE: 5G Network KPIs and Performance Benchmarks
SOURCE: ITU-R IMT-2020 Requirements, 3GPP TR 38.913, GSMA
DOMAIN: 5G Network Performance
════════════════════════════════════════════════════════════════

1. IMT-2020 MINIMUM REQUIREMENTS (ITU-R M.2410)

┌─────────────────────────────┬─────────────────────┬───────────┐
│ KPI                         │ eMBB                │ URLLC     │
├─────────────────────────────┼─────────────────────┼───────────┤
│ Peak DL data rate           │ 20 Gbps             │ —         │
│ Peak UL data rate           │ 10 Gbps             │ —         │
│ Peak spectral efficiency DL │ 30 bps/Hz           │ —         │
│ Peak spectral efficiency UL │ 15 bps/Hz           │ —         │
│ User experienced rate DL    │ 100 Mbps            │ —         │
│ User experienced rate UL    │ 50 Mbps             │ —         │
│ 5th percentile UE rate      │ 0.1 bps/Hz (DL)     │ —         │
│ Average spectral eff. DL    │ 7.8 bps/Hz (UMa)    │ —         │
│ Latency (user plane)        │ 4 ms                │ 1 ms      │
│ Latency (control plane)     │ 20 ms               │ 20 ms     │
│ Reliability                 │ —                   │ 99.999%   │
│ Connection density          │ 1,000,000/km²        │ —         │
│ Mobility                    │ 500 km/h            │ —         │
│ Area traffic capacity       │ 10 Mbps/m²          │ —         │
│ Energy efficiency           │ —                   │ —         │
└─────────────────────────────┴─────────────────────┴───────────┘

2. COMMERCIAL DEPLOYMENT KPIs

Network Availability:
  Target: 99.999% (5 nines) for critical slices
  Measurement: per cell, per hour, per slice
  Formula: (Available_time / Total_time) × 100%

Coverage:
  5G NR Coverage Probability: % of service area with 5G signal
  Target: 80% outdoor urban, 60% indoor
  Measurement: Drive test + RSRP maps, CQT (Call Quality Test)

Accessibility (Call/Session Setup):
  PDU Session Establishment Success Rate (PSSR):
    PSSR = (Successful_PDU_Setup / Attempted_PDU_Setup) × 100%
    Target: >99.5%
  Registration Success Rate > 99%

Retainability:
  PDU Session Drop Rate:
    Drop Rate = (Dropped_Sessions / Established_Sessions) × 100%
    Target: <0.5%

Throughput:
  Downlink: Median 100-500 Mbps (urban, 3.5GHz, 64T64R)
  Uplink: Median 30-100 Mbps
  Measured: Per active UE, per cell, per hour

Latency:
  User Plane (URLLC): <1ms air interface
  User Plane (eMBB): <4ms air interface
  E2E (UE to application server): 10-30ms typical public network

3. RAN KPIs

PRB Utilization: % of Physical Resource Blocks used
  Formula: Used_PRBs / Available_PRBs × 100%
  Alert threshold: >80% → capacity congestion risk

Cell Average RSRP (Reference Signal Received Power):
  Good: > -95 dBm
  Acceptable: -95 to -110 dBm
  Poor: < -110 dBm

SINR (Signal-to-Interference-plus-Noise Ratio):
  Excellent: > 20 dB (256QAM, max throughput)
  Good: 10-20 dB (64QAM-256QAM)
  Poor: < 0 dB (cell edge, QPSK only)

Handover Success Rate:
  Target: >98.5%
  HO Failure causes: radio link failure, missing neighbor, timing

4. NETWORK MANAGEMENT TOOLS

SON (Self-Organizing Networks):
  Self-Configuration: automatic parameter setup (PCI, TX power)
  Self-Optimization: ANR (Auto Neighbor Relations), MRO (Mobility Robustness)
  Self-Healing: automatic fault detection and recovery

AI/ML Analytics (NWDAF):
  Predictive congestion control
  Anomaly detection (fraud, faults)
  Slice SLA assurance
  Energy saving algorithms

Drive Testing vs CrowdSourcing:
  MDT (Minimization of Drive Tests): UE reports RSRP/RSRQ automatically
  Crowd-sourced: operator apps collect measurements from user devices
"""

DOCS["operations/O-RAN_architecture.txt"] = """
TITLE: O-RAN Alliance Architecture — Open RAN Technical Specifications
SOURCE: O-RAN Alliance Specifications (O-RAN.WG1, WG2, WG4)
DOMAIN: Open RAN
════════════════════════════════════════════════════════════════

1. O-RAN OVERVIEW

O-RAN Alliance (founded 2018, 300+ members) defines open, interoperable,
and intelligent RAN architecture. Goals:
  - Disaggregate RAN hardware and software
  - Multi-vendor interoperability (open interfaces)
  - Cloud-native deployment
  - AI/ML-driven RAN optimization via RIC

2. O-RAN FUNCTIONAL DECOMPOSITION

Traditional gNB → Split into 3 logical nodes:

O-RU (Open Radio Unit):
  - Lower PHY: FFT/iFFT, cyclic prefix, digital predistortion
  - RF: DAC/ADC, power amplifier, antenna interface
  - Open Fronthaul interface to O-DU

O-DU (Open Distributed Unit):
  - Upper PHY: channel coding, rate matching, scrambling
  - MAC: scheduling, HARQ, random access
  - RLC: segmentation, ARQ
  - Connected to O-RU via Open Fronthaul (7-2x split)
  - Connected to O-CU via F1 interface

O-CU (Open Central Unit):
  O-CU-CP: RRC (Radio Resource Control), PDCP-C
  O-CU-UP: PDCP-U (User Plane), SDAP
  E1 interface between O-CU-CP and O-CU-UP
  Xn interface to neighboring O-CUs
  N2/N3 to 5GC (AMF/UPF)

3. RIC — RAN INTELLIGENT CONTROLLER

Non-RT RIC (>1s control loop):
  - Runs on service management and orchestration (SMO) layer
  - Hosts rApps (radio applications): ML model training, long-term policy
  - A1 interface: policy guidance to Near-RT RIC
  - Collects telemetry, trains models

Near-RT RIC (10ms - 1s control loop):
  - Runs xApps (near-real-time applications)
  - E2 interface: to O-DU, O-CU for real-time KPI collection and control
  - Use cases:
    * QoS Optimization xApp: per-UE MCS/PRB adjustment
    * Traffic Steering xApp: load balancing between cells
    * Anomaly Detection xApp: fraud/fault detection
    * Energy Saving xApp: cell sleep mode scheduling

4. OPEN FRONTHAUL (7-2x SPLIT)

O-RAN WG4 Open Fronthaul specifications:
  - C-Plane: control messages (IQ data scheduling, beam forming vectors)
  - U-Plane: IQ data samples (digitized RF)
  - S-Plane: synchronization (1588v2 PTP, SyncE)
  - M-Plane: management (NETCONF/YANG)

Latency requirement: <100μs one-way
Bandwidth: 25 Gbps for 100MHz, 64T64R antenna

5. CLOUD RAN (vRAN/ORAN)

O-DU on COTS servers:
  - Intel x86 with FPGAs or Smart NICs for real-time processing
  - DPDK (Data Plane Development Kit) for packet processing
  - Accelerator cards: Intel ACC100 (LDPC/Turbo FEC)
  - OS: low-latency Linux (RT-patch, PREEMPT_RT)

Deployment on Kubernetes:
  - O-DU: StatefulSet with guaranteed CPU/memory (QoS class)
  - O-CU: stateless microservices (Horizontal Pod Autoscaling)
  - O-RU: hardware appliance (cannot virtualize RF)

6. MULTI-VENDOR INTEROPERABILITY

Challenges:
  - Interoperability testing at OTIC (Open Testing Integration Centers)
  - Performance parity with integrated solutions: 10-15% throughput gap
  - Fronthaul synchronization precision requirements

O-RAN plugfest events: quarterly testing of multi-vendor combinations
Conformance testing: TE&IV (Test & Integration) Working Groups
"""

# ────────────────────────────────────────────────────────────────
# CATÉGORIE 8 : 6G ET TENDANCES FUTURES (4 docs)
# ────────────────────────────────────────────────────────────────

DOCS["future/6G_vision_requirements.txt"] = """
TITLE: 6G Vision, Use Cases and Technical Requirements (IMT-2030)
SOURCE: ITU-R IMT-2030 Framework, Samsung 6G White Paper, Nokia Bell Labs
DOMAIN: 6G Future Networks
════════════════════════════════════════════════════════════════

1. 6G TIMELINE

2020: Research phase begins (Samsung, Nokia, Huawei, Ericsson papers)
2021: European 6G Flagship (Hexa-X project launched)
2022: ITU-R WP5D starts IMT-2030 framework
2023: ITU-R M.2160 — IMT-2030 Framework Recommendation published
2025: 3GPP study item on 6G (estimated)
2027-2028: First 6G NR specifications (Release 20+)
2030: Commercial 6G deployments begin

2. IMT-2030 USAGE SCENARIOS

Immersive Communication:
  - Holographic communication (6DoF, <1ms latency)
  - Extended Reality (XR): AR/VR/MR for work, entertainment
  - Haptic communication: touch feedback over network
  - Requirements: 1 Tbps peak, <0.1ms latency, high reliability

Hyper-Reliable & Low-Latency:
  - Industrial 6G: sub-0.1ms, 99.9999% reliability
  - Tele-surgery: haptic feedback, 0.1ms round-trip
  - Autonomous driving: cooperative sensing, 0.1ms

Massive Communication:
  - 10 billion devices globally (vs 1B in 5G)
  - Ambient IoT: battery-free, energy harvesting devices
  - Smart surfaces, smart buildings, connected everything

Ubiquitous Connectivity:
  - No dead zones: integrated terrestrial + satellite + HAPS
  - HAPS (High Altitude Platform Station): stratospheric (20km)
  - LEO satellite 6G: full global coverage

Integrated AI and Communication:
  - AI-native air interface: neural network-based PHY layer
  - Semantic communication: transmit meaning, not bits
  - Goal-oriented communication: task-driven optimization

Sensing and Communication:
  - Integrated Sensing and Communication (ISAC)
  - Base stations act as radar: environment mapping, gesture recognition
  - High-precision positioning: <1cm accuracy

3. KEY TECHNICAL REQUIREMENTS (TARGETS)

┌─────────────────────────────┬──────────────────┬────────────────┐
│ KPI                         │ 5G (IMT-2020)    │ 6G (IMT-2030)  │
├─────────────────────────────┼──────────────────┼────────────────┤
│ Peak data rate              │ 20 Gbps          │ 1 Tbps         │
│ User experienced rate       │ 100 Mbps         │ 1 Gbps         │
│ Air interface latency       │ 1 ms (URLLC)     │ 0.1 ms         │
│ Reliability                 │ 99.999%          │ 99.9999%       │
│ Device density              │ 1M/km²           │ 10M/km²        │
│ Mobility                    │ 500 km/h         │ 1000 km/h      │
│ Spectrum efficiency         │ 3× over 4G       │ 3× over 5G     │
│ Positioning accuracy        │ 1m outdoor       │ 1 cm indoor    │
│ Energy efficiency           │ 100× over 4G     │ 10× over 5G    │
└─────────────────────────────┴──────────────────┴────────────────┘

4. KEY 6G TECHNOLOGIES

Terahertz (THz) Communication:
  Frequency: 0.1-10 THz (100GHz-10,000GHz)
  Bandwidth: up to 1 THz → potential Tbps data rates
  Challenge: severe free-space loss (α ∝ f²), molecular absorption
  Range: <10m indoor, <100m outdoor (with RIS/beamforming)
  Applications: ultra-high density indoor hotspots, kiosk download

Reconfigurable Intelligent Surfaces (RIS):
  Passive reflecting elements (thousands of passive elements)
  Electronically controlled phase shifts → steer reflected signal
  No RF chain needed: ~5-10 dB passive gain
  Applications: non-line-of-sight coverage, interference suppression
  Release 18: RIS study item in 3GPP (started)

AI-Native Air Interface:
  Replace traditional signal processing with deep neural networks
  - Channel estimation: DNN outperforms MMSE at low SNR
  - Autoencoder end-to-end: joint TX-RX optimization
  - Semantic encoder: transmit semantic features, not raw bits
  Challenge: model updates, adversarial robustness

5. NON-TERRESTRIAL NETWORKS (NTN)

LEO (Low Earth Orbit) Satellites: 600-1200 km altitude
  Latency: 5-15ms (LEO) vs 600ms (GEO)
  Coverage: polar regions, oceans, rural
  Constellations: Starlink (~5000), OneWeb (~600), Amazon Kuiper

HAPS (High Altitude Platform Station): 20km stratosphere
  Single HAPS: ~200km coverage radius
  Backhaul + access in one platform
  Lower latency than LEO (no orbital delay)

3GPP NTN in Release 17-18: NR and IoT (NB-IoT/eMTC) over satellite/HAPS
6G: seamless terrestrial + NTN integration, single unified air interface
"""

DOCS["future/AI_ML_in_5G_networks.txt"] = """
TITLE: AI and Machine Learning in 5G Networks — NWDAF, RIC xApps, O-RAN AI
SOURCE: 3GPP TS 23.288, O-RAN AI/ML WG, ETSI ENI
DOMAIN: AI/ML in Telecommunications
════════════════════════════════════════════════════════════════

1. AI/ML IN 5G NETWORK ARCHITECTURE

3GPP defines AI/ML framework centered on NWDAF (Network Data Analytics Function).
NWDAF collects data from all 5GC NFs and provides analytics/predictions.

AI/ML Use Cases in 5GC (3GPP TS 23.288):
  A. Network load analytics (per NF, per slice, per area)
  B. Network performance analytics (QoS, throughput prediction)
  C. Abnormal behavior detection (UE anomalies, NF failures)
  D. Slice SLA prediction and assurance
  E. UE mobility prediction (ML-based trajectory prediction)
  F. Congestion prediction (anticipate and prevent)

2. NWDAF ARCHITECTURE

NWDAF Services:
  - Nnwdaf_AnalyticsSubscription: subscribe to analytics reports
  - Nnwdaf_AnalyticsInfo: immediate analytics query
  - Nnwdaf_MLModelProvision: provide/train ML models

Data collection:
  - OAM (Operation, Administration, Maintenance): performance counters
  - NF events: AMF, SMF, PCF push relevant events
  - UDR: subscriber data for personalized predictions
  - AF: application-layer metrics

Release 17 NWDAF enhancements:
  - MTLTF (Model Training LTF) / MLTF (Model Learning Transfer Function)
  - Federated learning: privacy-preserving distributed model training
  - Multiple NWDAFs: hierarchical (local + regional + national)

3. AI/ML IN O-RAN (RIC xAPPS)

Near-RT RIC xApps powered by ML:

Traffic Steering:
  Input: per-UE RSRP, throughput, PRB usage, load reports
  Model: DQN (Deep Q-Network) or LSTM for cell selection
  Output: A1 policy → xApp steers UE to optimal cell
  Gain: 10-20% capacity improvement in loaded networks

MCS/Scheduling Optimization:
  Input: CQI history, BLER, buffer status
  Model: Contextual bandit or online RL
  Output: preemptive MCS selection (ahead of AMC feedback)
  Gain: 5-10% throughput improvement, 20% HARQ retransmission reduction

Predictive Handover:
  Input: UE velocity, trajectory, signal trends
  Model: GRU (Gated Recurrent Unit) sequence prediction
  Output: prepare target cell before threshold trigger
  Gain: 40% reduction in handover failures at high speed

Energy Saving:
  Input: per-cell PRB usage (time series), UE count, traffic forecast
  Model: Random Forest for sleep scheduling decision
  Output: cell carrier shutdown schedule (off-peak periods)
  Gain: 10-30% energy saving with <1% throughput impact

4. AI/ML CHALLENGES IN TELECOM

Data Quality:
  - Missing counters, incorrect timestamps, vendor differences
  - Data silos: RAN, Core, transport managed separately
  - Privacy: UE data, call records (GDPR compliance)

Model Drift:
  - Network topology changes (new sites, spectrum refarming)
  - Traffic pattern changes (COVID effect, major events)
  - Requires continuous model retraining (MLOps pipeline)

Real-Time Constraints:
  - Near-RT RIC: decisions every 10-100ms
  - Deep NNs may be too slow: compressed models (pruning, quantization)
  - Edge inference: model deployed to gNB/O-DU (TensorFlow Lite)

Explainability (XAI):
  - Network engineers need to understand why AI made a decision
  - Regulatory requirements (EU AI Act): explainable automated decisions
  - LIME, SHAP for feature importance in telecom ML

5. FEDERATED LEARNING IN TELECOM

Cross-silo FL: multiple operators collaborate without sharing raw data
  - Train global model (e.g., channel predictor) across operators
  - Privacy: only model gradients shared, not call records
  - Challenge: non-IID data distributions across operators

Cross-device FL: millions of UEs train model locally
  - Application: next-word prediction, channel feedback compression
  - Challenge: communication overhead, device availability
"""

# ────────────────────────────────────────────────────────────────
# CATÉGORIE 9 : RÉSEAUX MOBILES EN AFRIQUE (contexte Sénégal)
# ────────────────────────────────────────────────────────────────

DOCS["regional/5G_Africa_deployment.txt"] = """
TITLE: 5G Deployment in Africa — Status, Challenges and Opportunities
SOURCE: GSMA Mobile Economy Sub-Saharan Africa 2023, ITU Africa Reports
DOMAIN: 5G Africa Telecommunications
════════════════════════════════════════════════════════════════

1. 5G STATUS IN AFRICA (2024)

5G launched countries in Africa:
  - South Africa: First sub-Saharan 5G (2020), MTN and Vodacom
  - Nigeria: 5G launch (2022), MTN Nigeria, Airtel
  - Kenya: Safaricom 5G (2022), major cities
  - Ethiopia: Ethio Telecom (2023)
  - Morocco: 5G auction planned 2024
  - Senegal: 5G roadmap planned, currently 4G LTE advanced

Mobile Technology Mix in Sub-Saharan Africa (2023):
  4G: 30% connections
  3G: 40% connections
  2G: 25% connections
  5G: <1% connections
  Projected 5G: 5-10% by 2030 (GSMA)

2. FREQUENCY SPECTRUM IN AFRICA

3.5 GHz availability: variable by country
  - Some countries: military/satellite incumbents need clearing
  - Digital dividend (700/800 MHz): key for 4G/5G rural coverage
  - 26 GHz mmWave: limited initial deployment

Sub-Saharan Africa spectrum challenges:
  - Limited 3.5GHz cleared (military radar in some countries)
  - 2.6 GHz TDD: widely licensed (LTE, evolving to 5G NR)
  - 700 MHz: key for rural coverage, analog TV switchoff ongoing

3. INFRASTRUCTURE CHALLENGES

Power Infrastructure:
  - Frequent power outages: base stations need diesel generators
  - 5G consumes 3× more power than 4G per site
  - Renewable energy (solar + battery): emerging solution
  - TCO impact: energy is 30-40% of OPEX in Africa

Fiber Backhaul:
  - Limited fiber penetration inland
  - Coastal submarine cables: good international connectivity
  - Last-mile: microwave/satellite backhaul dominates
  - 5G NR IAB (Integrated Access and Backhaul): promising for densification

Handset Affordability:
  - 5G smartphone prices: $200-500 (barrier for mass market)
  - 4G devices: mainstream at $50-100
  - 5G mass market Africa: expected 2027-2030

4. SENEGAL TELECOMMUNICATIONS CONTEXT

Operators:
  - Orange Sénégal (Sonatel): market leader, ~55% market share
  - Free Sénégal (Expresso): second operator
  - Togocom: regional presence

Current Networks (2024):
  - 4G LTE: available in Dakar and major cities
  - 3G: widespread coverage
  - 2G (GSM): rural coverage backbone

5G Roadmap:
  - ARTP (Autorité de Régulation des Télécommunications) spectrum study
  - 5G expected: 2025-2027 initial deployment
  - Focus: Dakar, Saint-Louis, Thiès first
  - Initial use case: eMBB (enhanced broadband for urban users)

Digital Economy Impact:
  - 5G + edge computing: support fintech (wave, orange money at scale)
  - Smart port (Port de Dakar): IoT sensors, 5G private network potential
  - Smart agriculture: NB-IoT for precision farming (groundnut basin)

5. BUSINESS MODELS FOR 5G AFRICA

B2C (Consumer):
  - Fixed Wireless Access (FWA): replace fixed broadband, common in Africa
  - 5G smartphone: early adopters in urban centers

B2B (Enterprise):
  - Mining: Zambia, DRC — private 5G for mine automation
  - Ports and logistics: smart container tracking
  - Healthcare: telemedicine over 5G
  - Agriculture: precision farming with drones + 5G backhaul

Operator Revenue Strategy:
  - 5G: 10-15% premium on data packages
  - Enterprise slices: MNO-as-a-Service model
  - MVNO hosting on 5G slices
"""

# ────────────────────────────────────────────────────────────────
# GÉNÉRATION DES FICHIERS
# ────────────────────────────────────────────────────────────────

manifest = {"generated_at": str(datetime.now()), "categories": {}, "total_docs": 0}
stats = {}

for filepath, content in DOCS.items():
    full_path = BASE / filepath
    full_path.parent.mkdir(parents=True, exist_ok=True)
    full_path.write_text(content.strip(), encoding="utf-8")
    
    category = filepath.split("/")[0]
    if category not in stats:
        stats[category] = []
    stats[category].append(str(full_path))

total = sum(len(v) for v in stats.values())

print("\n" + "═"*60)
print("  CORPUS SYNTHÉTIQUE — RAPPORT DE GÉNÉRATION")
print("═"*60)
for cat, files in stats.items():
    chars = sum(len((BASE / f.replace(str(BASE)+"/","")).read_text(encoding='utf-8') 
                    if False else open(f, encoding='utf-8').read()) for f in files)
    print(f"  {cat:35s} → {len(files):2d} docs  ({chars//1000}k chars)")
    manifest["categories"][cat] = {"count": len(files), "files": files}

print("─"*60)
print(f"  {'TOTAL':35s} → {total:2d} documents")
print("═"*60)

manifest["total_docs"] = total
(Path("data") / "corpus_manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False)
)
print("\n Manifeste sauvegardé : data/corpus_manifest.json\n")
