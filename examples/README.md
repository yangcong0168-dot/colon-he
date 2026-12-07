# Two public DSS colon photographs

Upload either `impc_ring.jpg` through the local web page. The JPEGs carry microscope calibration measured from the original printed 0.2 mm bar. The preparation script updates JFIF metadata and verifies every decoded RGB pixel against the deposited photograph. The original link, native checksum, section-specific reference score and modifications are recorded in each `source.json`.

| Photograph | Source epithelial score | Software continuous estimate | Crypt measurement |
|---|---:|---:|---|
| [First pre-ranked eligible example](impc_ring/impc_ring.jpg) | 3 | 2.68 | Review required. The predicted mucosa extends into bright glass, and the public fraction is withheld. [Overlay](impc_ring/analysis/overlay.png) |
| [First pre-ranked eligible example with source score 0](impc_low/impc_ring.jpg) | 0 | 0.00 | The software reports 14.26% crypt area within its mucosa mask. Several recognizable crypts remain unsegmented, and portions of the transverse tissue extend beyond the photograph. [Overlay](impc_low/analysis/overlay.png) |

The photographs differ in illumination and tissue appearance. The source supplies epithelial grades for both. Pixel-wise crypt and mucosal reference outlines are unavailable for these images. The full test cohort gives the performance estimate. [All 308 primary test photographs](../reports/impc_test_sections.csv) · [New recorded dates and litters](../reports/impc_replication/README.md)

Both source images are from the International Mouse Phenotyping Consortium, Wellcome Sanger Institute and the 3i consortium, BioImage Archive accession S-BIAD3147, under CC BY 4.0. [Accession](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3147) · [License](https://creativecommons.org/licenses/by/4.0/)
