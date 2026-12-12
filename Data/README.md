# Data

Both datasets are public third-party benchmarks and are **not** redistributed here. Download them from the official pages, place them as shown below, and the scripts rebuild exactly the inputs used in the paper.

## UNSW-NB15

Source: <https://research.unsw.edu.au/projects/unsw-nb15-dataset> (folder "CSV Files").

We use the four full flow files loaded as 2,540,047 physical CSV records, not the pre-split training and testing sets. The official UNSW page reports 2,540,044 logical records. This three-record discrepancy appears across public copies of the four-part release. Record the hashes and row counts of the downloaded files before preprocessing. An exact metric comparison requires the same physical release used to produce the reference results.

```
data/raw/unsw-nb15/
    NUSW-NB15_features.csv
    UNSW-NB15_1.csv
    UNSW-NB15_2.csv
    UNSW-NB15_3.csv
    UNSW-NB15_4.csv
```

## CICDDoS2019

Source: <https://www.unb.ca/cic/datasets/ddos-2019.html> (archives `CSV-01-12.zip` and `CSV-03-11.zip`, about 31 GB uncompressed).

Unzip each archive and put its CSV files directly in these folders:

```
data/raw/cicddos2019/CSV-03-11/   LDAP.csv MSSQL.csv NetBIOS.csv Portmap.csv Syn.csv UDP.csv UDPLag.csv
data/raw/cicddos2019/CSV-01-12/   DrDoS_LDAP.csv DrDoS_MSSQL.csv DrDoS_NetBIOS.csv DrDoS_UDP.csv Syn.csv UDPLag.csv
```

The other 12 January files (DNS, NTP, SNMP, SSDP, TFTP) are not used.

The official CIC page permits redistribution with the required dataset citation. The raw archives are not embedded here because the selected files occupy about 31 GB after extraction. The row-key manifests and compact test predictions are included so result tables and figures do not require the raw archives.

### The 1% subsets

Training on all 50 million CICDDoS2019 flows was not feasible on our hardware. The paper uses every benign flow plus a uniform 1% sample of attack flows. On 11 March it keeps all UDPLag flows, because a 1% sample would leave only about 19 of them.

`src/sample_cicddos2019.py --mode exact` (the default) rebuilds the paper's subsets row for row. It uses the manifests in `data/manifests/`, which hold one 16-digit BLAKE2b hash per kept row. Each hash covers the row's original index column, Flow ID, Source Port, Timestamp and Label. The manifests contain only these hashes: no traffic data and no addresses.

Some rows in `Syn.csv` (11 March) share a hash. These rows are exact duplicates, and `src/prep.py` removes them before any split, so they do not affect the results. We checked that the exact mode, followed by `prep.py`, reproduces the paper's processed arrays bit for bit.

`--mode fresh --seed N` draws a new sample with the same rule. Results then differ slightly from the paper.

## Paths

All locations can be changed with environment variables (see `src/config.py`):
- `HTTA_RAW` for the raw data, default `data/raw`
- `HTTA_DATA` for the processed arrays, default `data/processed`

Full execution writes processed arrays and results under `reproduced/` when started with `./reproduce.sh full`. The source archives under `data/raw/` are never modified.

Run a fast layout check before preprocessing:

```bash
python src/validate_raw_data.py
```

To preserve the exact source snapshot, record file sizes and SHA-256 hashes once after extraction:

```bash
python src/validate_raw_data.py --hash-record data/raw-source-hashes.json
```
