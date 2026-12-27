# Barro Alto: Predicting Nickel, Iron and Oxides from Hyperspectral Data

Machine learning in Python to predict nickel (Ni), iron (Fe), magnesium oxide (MgO) and aluminium oxide (Al2O3) from proximal spectra and EnMAP hyperspectral satellite imagery, for the Barro Alto project in Brazil.

I worked on this project as a Geospatial Data Scientist at the GFZ Helmholtz Centre for Geosciences in Potsdam, Germany, from April to September 2024.

## At a glance

| | |
|---|---|
| **Goal** | Predict element concentrations from spectral data |
| **Spectral data** | Proximal spectra (350–2500 nm) and EnMAP satellite imagery |
| **Reference data** | Geochemical measurements of drill-hole samples |
| **Models** | PLSR, Random Forest, SVR and neural networks |
| **Best results** | Test R² of 0.83 (Al2O3) and 0.79 (Fe) from spectra resampled to EnMAP |

## Workflow

```mermaid
flowchart TD
    A[Geochemical measurements] --> C[Combined dataset]
    B[Proximal spectra] --> C
    E[EnMAP imagery] --> C
    C --> D[Cleaning and top-layer selection]
    D --> F[Model tuning with cross-validation]
    F --> G[Evaluation on test data]
    G --> H[Important wavelengths]
```

## Results

Test R² with PLSR:

| Data | Ni | Fe | MgO | Al2O3 |
|---|---|---|---|---|
| Proximal spectra, resampled to EnMAP | 0.45 | 0.79 | 0.71 | 0.83 |
| EnMAP satellite data | 0.22 | 0.53 | 0.47 | 0.59 |

- Fe, MgO and Al2O3 can be predicted well from proximal spectra.
- Nickel is the most difficult element with every model tested.
- Accuracy is lower with satellite data, but the order of the elements stays the same.

### Selected figures

**Continuum-removed spectra**

![Continuum-removed spectra](figures/spectra.png)

**PLSR test results from proximal spectra**

![PLSR test results](figures/plsr_test.png)

**PLSR test results from EnMAP**

![PLSR test results with EnMAP](figures/enmap_plsr_test.png)

**Random Forest feature importance by wavelength**

![Feature importance](figures/feature_importance.png)

## Notebooks

Each notebook can be opened on GitHub and shows its saved results.

| Notebook | Content |
|---|---|
| [01](01_data_preparation.ipynb) | Data preparation |
| [02](02_outlier_detection.ipynb) | Outlier detection for nickel |
| [03](03_exploring_spectra.ipynb) | Exploring the spectra |
| [04](04_plsr_four_elements.ipynb) | Predicting four elements with PLSR |
| [05](05_random_forest_vnir.ipynb) | Random Forest for the visible and near-infrared range |
| [06](06_random_forest_feature_importance.ipynb) | Which wavelengths matter? Random Forest |
| [07](07_nickel_svr.ipynb) | Predicting nickel with support vector regression |
| [08](08_nickel_permutation_importance.ipynb) | Which wavelengths matter for nickel? |
| [09](09_neural_network_top_layer.ipynb) | Neural network for the top layer |
| [10](10_neural_network_all_depths.ipynb) | Deeper neural network with samples from all depths |
| [11](11_enmap_plsr.ipynb) | Predicting four elements from EnMAP satellite data |

`modelling_utils.py` and `neural_network_utils.py` contain the functions shared by several notebooks.

The figures and metrics come from the original project runs. The code was tidied for publication, and data tables are not shown because the project data are not public.

## Getting started

```bash
pip install -r requirements.txt
```

The notebooks expect the project files in a `data` folder. They cannot be fully re-run without your own data. EnMAP imagery can be requested through the [EnMAP website](https://www.enmap.org).

## Author

**Mahsa Nakhostinrouhi**
Earth observation data scientist, PhD in Remote Sensing and GIS
GitHub: [MahsaNR](https://github.com/MahsaNR)

## Acknowledgements

This work was carried out at the GFZ Helmholtz Centre for Geosciences, Potsdam.
