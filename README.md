# SatyaNetra

**Satellite-Locked Civic Escrow for Verifiable Public Green Infrastructure**

SatyaNetra bridges **Sustainability** and **Connectivity** by converting public funding for tree plantations, lake restorations, and urban green belts into automated, **pay-for-survival** contracts. Instead of relying on manual sign-offs and easily staged ground photographs, SatyaNetra uses an automated **Space Oracle** powered by Sentinel-2 multispectral imagery and anchors every verification verdict on an **IBM Z LinuxONE** ledger.

---

## The Problem

Every year, thousands of crores allocated to urban afforestation, water-body rejuvenation, and green-belt development are lost to **ghost projects**:
- **Inspector–Contractor Collusion:** Paper measurement books and subjective field inspections create single points of human corruption.
- **Plant-and-Abandon Cycles:** Contractors collect full payouts shortly after planting, leaving saplings to die or restored lakes to dry out.
- **Unchecked Encroachment:** Public green zones and lakebeds are quietly filled with debris or concrete after inauguration.
- **Zero Public Auditability:** Citizens have no independent, tamper-evident way to verify whether local ward funds delivered real ecological outcomes.

---

## The Solution

SatyaNetra locks each public project's **GPS polygon** and **budget** into an automated verification and payout pipeline:

1. **3-Tranche Escrow State Machine (`30 / 30 / 40`):**
   - **Tranche 1 — Mobilization (30%):** Released when the exact project GPS polygon is locked and the baseline satellite snapshot is recorded.
   - **Tranche 2 — Execution (30%):** Released only when orbital imagery confirms initial ecological progress (canopy emergence or water spread) with no illegal construction.
   - **Tranche 3 — Survival (40%):** Held until follow-up passes confirm sustained survival. Failed milestones or encroachment spikes automatically **freeze remaining funds**.
2. **Automated Space Oracle (Sentinel-2 L2A):**
   - Pulls live, cloud-masked multispectral data from the **Copernicus Data Space Ecosystem (CDSE)**.
   - Runs **Pixel-Level Rate-of-Change (PRC)** verification at 10 m resolution across four spectral indices (`NDVI`, `NDWI`, `NDBI`, `BSI`) so contractors cannot mask concrete encroachment inside a polygon average.
3. **Tamper-Evident Ledger (IBM Z LinuxONE):**
   - Canonicalizes every audit payload (polygon, acquisition window, spectral deltas, pixel ratios, and escrow verdict), computes a **SHA-256 cryptographic proof**, and logs it immutably on **IBM Z LinuxONE**.
4. **Citizen Ward Audits & 1-Click Audit PDFs:**
   - Any citizen can inspect ward projects on the interactive map, compare Before/After spectral layers, verify imagery directly in **Copernicus Browser**, and export a tamper-evident **Audit PDF** in one click.

---

## Spectral Verification Indices

SatyaNetra processes atmospherically corrected **Sentinel-2 Level-2A** bands with **Scene Classification Layer (`SCL`)** cloud and shadow masking:

| Index | Formula (Sentinel-2 Bands) | Ecological / Civic Signal | Escrow Role |
| :--- | :--- | :--- | :--- |
| **NDVI** | `(B08 - B04) / (B08 + B04)` | Vegetation density & chlorophyll health | Verifies plantation & green-belt survival |
| **NDWI** | `(B03 - B08) / (B03 + B08)` | Surface water extent & moisture | Verifies lake rejuvenation & desilting |
| **NDBI** | `(B11 - B08) / (B11 + B08)` | Built-up concrete & urban structures | Triggers automatic **Fund Freeze** on encroachment |
| **BSI** | `((B11 + B04) - (B08 + B02)) / ((B11 + B04) + (B08 + B02))` | Exposed soil, clearing & debris dumping | Detects illegal land clearing or landfilling |

### Safeguards Built Into the Oracle
- **Cloud-Cover Protection:** If cloud-free valid pixels fall below `60%` of the polygon, the contract enters `PENDING_SATELLITE_PASS` instead of triggering a false freeze.
- **Spatial Denoising:** Applies morphological filtering (`2x2` opening) to eliminate single-pixel sensor edge noise along roads and lake banks.
- **Sensor-Agnostic Tiered Design:** Sentinel-2 (10 m) audits macro civic tenders (>1 hectare) at zero marginal cost, while the same escrow state machine and ledger support micro-projects (<1 hectare) via geofenced citizen photo proofs or commercial high-resolution imagery.

---

## System Architecture

1. **Frontend (Interactive Civic Map & Dashboard):** Displays project GPS polygons, live Copernicus WMS spectral layers, Before/After visual overlays, 3-Tranche Escrow status, SHA-256 ledger badges, and 1-click Audit PDF export.
2. **Backend (FastAPI Space Oracle):** Authenticates with CDSE via cached OAuth2 tokens, queries the Statistical and Process APIs, computes pixel-level deltas and escrow transitions, generates canonical SHA-256 proofs, and serves Audit PDFs.
3. **Earth Observation Layer (Copernicus Data Space Ecosystem):** Provides Sentinel-2 L2A bands, server-side evalscript cloud masking (`SCL`), WMS tile streaming, and deep-link verification in Copernicus Browser.
4. **Immutability Layer (IBM Z LinuxONE):** Stores SHA-256 verification proofs and escrow verdicts to prevent retroactive record tampering.

---

## Tech Stack

- **Satellite & Geospatial:** Sentinel-2 L2A, Copernicus Data Space Ecosystem (Statistical API, Process API, OGC WMS), GeoJSON, NumPy, SciPy
- **Backend:** Python 3.10+, FastAPI, Uvicorn, `httpx`, Pydantic
- **Trust & Auditability:** SHA-256 Canonical Hashing, IBM Z LinuxONE Ledger, Automated Audit PDF Generation
- **Frontend:** Web Dashboard with Interactive Ward Map (Leaflet / Mapbox), Spectral Layer Toggles, Copernicus Browser Deep-Links

---

## Getting Started

### Prerequisites
- Python `3.10+`
- Node.js `18+` (for the frontend)
- A free [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/) account with:
  - **OAuth Client Credentials** (`Client ID` and `Client Secret` from User Settings)
  - **WMS Configuration Instance ID** (from the Sentinel Hub Configuration Utility, for live map layers)

### 1. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/satyanetra.git
cd satyanetra
