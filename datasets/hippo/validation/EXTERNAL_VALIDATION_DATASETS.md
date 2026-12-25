# Measured external datasets relevant to HIPPO

Reviewed 2026-12-24. These datasets have **different people and implants** from
the HFValid-derived HIPPO designs. They cannot be joined by patient ID or used
as ground-truth labels for HIPPO's 281 simulated designs.

| Dataset | Measured outcome and access | Useful HIPPO check | Direct label match? |
| --- | --- | --- | --- |
| [OrthoLoad hip database](https://orthoload.com/database/) ([study describing standardized in-vivo loads](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0155612)) | Instrumented total-hip implants measure in-vivo joint-force magnitude and direction during activities. Public access is reported; check original terms before using or redistributing files. | Compare prescribed axial/oblique 1800 N scenarios with measured loading envelopes and choose prospective additional load cases. | No: different implanted subjects, no matching HIPPO geometries. |
| [Leeds postoperative THR motion dataset](https://archive.researchdata.leeds.ac.uk/1521/) | Motion capture and force-plate recordings for 137 postoperative patients across walking and other activities; public CC BY 4.0 files. | External movement and ground-reaction-force distributions; joint loads would require a separate musculoskeletal model. | No. |
| [ACORN arthroplasty outcomes registry](https://researchdata.edu.au/acorn-arthroplasty-clinical-registry-national/1957421) ([registry access note](https://www.acornregistry.org/rr.html)) | Public de-identified preoperative data and six-month patient-reported outcomes for elective hip/knee replacements; CC BY 4.0. | Clinical endpoint definitions and cohort-level context for any future clinical study. | No: no matched HFValid CT, HIPPO implant design, or simulation. |
| [Leeds physical hip-simulator dataset](https://archive.researchdata.leeds.ac.uk/75/) | Public CC BY 4.0 measured simulator loads, angular displacement, polyethylene liner wear, penetration and surface maps. | Test a separate bearing-wear or loading module against physical measurements. | No: bearing/liner mechanics, not femoral stem stress or bone–stem micromotion. |
| [Leeds hip-simulator edge-loading wear](https://archive.researchdata.leeds.ac.uk/160/) | Public CC BY 4.0 gravimetric wear of PE and XLPE liners under standard and edge loading. | Physical wear endpoint for a future bearing model. | No. |
| [Hossain stochastic lattice tests](https://data.mendeley.com/datasets/sx426rr8k4/1) | Public CC BY 4.0 mechanical-test data for additively manufactured stochastic structures; the local physical-evidence audit records 150 force-displacement curves for printed Ti-6Al-4V specimens. | Test a separate porous-material/coupon response model and its orientation dependence. | No: no matched femur or stem. |
| [Ghafoor Ti-6Al-4V lattice tests](https://data.mendeley.com/datasets/vt8nn56839/1) | Public CC BY 4.0 compression, micro-CT, microscopy and stress-strain data for two printed lattice architectures. | Check assumptions about printed-lattice mechanics and defects. | No: coupon geometries and loading differ from HIPPO stems. |

## Open geometry source without measured mechanical outcomes

[IFFPred](https://amsacta.unibo.it/id/eprint/8058/) provides 11 anonymized
femur CT cases, bone segmentations, and surgeon-positioned hip stem and rasp
geometries under CC BY 4.0. It could test transfer to real stem geometry and
different anatomies, but the repository description does not provide a
matched experimental micromotion or clinical-outcome label.

## Strong mechanical dataset that is **not open-access data**

[FEMHALS](https://zenodo.org/records/21494458) describes 94 human femora from
47 donors with QCT, DXA and measured femoral-neck compression properties,
alongside FE results. Its files are restricted and require a request and data
use agreement. It concerns neck samples, not HIPPO's implanted stems.

## Honest validation boundary

None of the confirmed openly accessible datasets above supplies the same
anatomy, implanted geometry, interface, loading setup **and** measured stem
outcomes for any HIPPO design. OrthoLoad can challenge load assumptions;
Leeds can challenge activity or bearing-wear models; ACORN can frame clinical
outcomes; Hossain and Ghafoor can challenge lattice material behavior. A direct validation of HIPPO's interface micromotion, stress or
design ranking still requires matched implanted-bone experiments or a
prospective clinical dataset. No external measurements have been appended to
the frozen 281-design release.

## First benchmark result: hip contact-force magnitude

Both HIPPO loading directions use 1,800 N. In an instrumented-implant
study, 1,800 N was the reported average walking peak. The same study
reported high peaks of 3,900 N for walking and 4,200 N for stair ascent,
about 2.17 and 2.33 times the HIPPO load. In a separate standardized
analysis of instrumented implants, the HIGH100 walking peak was 2,880 N,
1.60 times the HIPPO load. HIGH100 is a standardized high-load profile
derived from telemetry, rather than a single observed patient peak.
[2010 measured-load study](https://doi.org/10.3233/BME-2010-0616)
and [2016 standardized profiles](https://doi.org/10.1371/journal.pone.0155612).

The 1,800 N magnitude is defensible as a nominal walking case. These
comparisons show that the frozen scenarios do not cover the higher loads
reported in either study. The check compares resultant magnitude only.
Vector directions, moments, muscle forces and the implant response were
not compared. Hossain and Ghafoor are candidates for a separate coupon
benchmark with matched geometry and loading. ACORN provides clinical
endpoint context for a separate study.

## Coupon benchmark results

The Hossain specimen workbook matched 150 titanium curve IDs. Within each of
the 30 variant-orientation groups, five replicates were used to compute sample
standard deviations and coefficients of variation. The median within-group
elastic modulus coefficient of variation was 1.51%, with a range of 0.51% to
11.36%. Group mean modulus ranged from 273 to 804 MPa. The measured coupon
modulus includes the effect of the lattice architecture and differs from the
bulk solid titanium modulus. See the [group statistics](Hossain_Ti6Al4V_variability.csv),
[summary](Hossain_Ti6Al4V_variability.json), and [raw curve quality audit](Hossain_coupon_curve_audit.json).
[Source workbook and curves](https://data.mendeley.com/datasets/sx426rr8k4/1)

The Ghafoor study reported compressive yield increases of about 99% for OOCS
and 89% for HRS between the zero-field and 0.42 T processing conditions. A
nominal model holding geometry, elastic properties, and boundary conditions
fixed gives the same response under both process labels. This is a check of
the fixed-material assumption. A quantitative coupon FE comparison still
needs interoperable CAD or meshes, the mapping to measured traces, and a
common elastic fit window. The frozen HIPPO model has no yield prediction.
[Process sensitivity check](Ghafoor_process_assumption_check.json) ·
[Source study](https://www.sciencedirect.com/science/article/pii/S0924013626003122)
