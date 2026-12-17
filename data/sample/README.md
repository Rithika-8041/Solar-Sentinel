# Sample data

Both files are real measurements, averaged to 5 minutes, with impossible values removed.

**nist_april_2016.csv** comes from the NIST Ground array, 10 April to 6 May 2016.
Source: Boyd M, Chen T, Dougherty B (2017) NIST Campus Photovoltaic (PV) Arrays and Weather
Station Data Sets. National Institute of Standards and Technology. https://doi.org/10.18434/M3S67G
The National Institute of Standards and Technology is acknowledged as the source of the data.
This file was changed from the original: one period was selected, readings were averaged to
5 minutes and panel sensors 1-9 were combined. The data is provided by NIST "as is", without
warranty of any kind, and may be subject to foreign copyright.

**reunion_february_2022.csv** comes from inverter 1 of a rooftop plant in La Reunion, February 2022.
Source: Graillet A. et al. (2022), https://doi.org/10.5281/zenodo.7828879, licence CC BY 4.0.
This file was changed from the original: one month was selected and readings were averaged to
5 minutes. `fault_code` is the shading label from the source (0 means no shading).
