# APcNER · Clinical named entity recognition

[Paper in Journal of Biomedical Informatics](https://doi.org/10.1016/j.jbi.2019.103356) · [Results notebook](results_analysis.ipynb) · [Evaluation files](results/)

Can a medical terminology help a neural tagger learn from a small annotated corpus? We compared terminology matching, a bidirectional GRU with a conditional random field (biGRU-CRF), and a hybrid model that feeds terminology matches into the neural tagger.

The French APcNER corpus contains **4,837 annotated entities in 147 documents**. It covers medications, signs or symptoms, diseases or disorders, diagnostic procedures or lab tests, and therapeutic procedures.

## Drug name recognition on APcNER

| Model | Exact-match F1 |
| --- | ---: |
| Terminology matching | 75.0% |
| biGRU-CRF | 81.9% |
| biGRU-CRF with terminology features | 88.4% |

These scores concern drug names only. Across all five entity types the hybrid model reached 69.5% micro-averaged exact-match F1.

## Notebook guide

- [French medication extraction](APcNER_med_only.ipynb) isolates drug names for comparison with the English task.
- [French multi-entity extraction](APcNER_five_entitites.ipynb) covers all five categories.
- [i2b2 2009](i2b2_2009.ipynb) evaluates medication extraction in English.
- [Results analysis](results_analysis.ipynb) compares performance across settings. The [results folder](results/) includes metrics and the i2b2 split identifiers.

## Data access and dependencies

The notebooks document the original training and evaluation workflow. The French corpus requires project review by the scientific and ethics committee of the [AP-HP clinical data warehouse](https://recherche.aphp.fr/eds/recherche/). Obtain the i2b2 data separately through its access process. Split identifiers alone do not provide the records.

The experiments use [NCRF++](https://github.com/jiesutd/NCRFpp) and terminology features based on Apache UIMA, CoreNLP and DKPro. See [the AP-HP dictionary component](https://github.com/EDS-APHP/uima-aphp/tree/master/uima-dict) for the matching rules and their license.

## Citation

Lerner I, Paris N, Tannier X. [Terminologies augmented recurrent neural network model for clinical named entity recognition](https://doi.org/10.1016/j.jbi.2019.103356). *Journal of Biomedical Informatics*, 2019.
