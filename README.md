# Mapping Humanitarian Harm

**An independent data-science project on recorded organized violence and forced displacement in Nigeria, Sudan and Ethiopia (2015–2025).**

This project combines the Uppsala Conflict Data Program's Georeferenced Event Dataset (UCDP GED v26.1) with UNHCR population statistics. It uses Python to summarize recorded events, event-level fatality estimates and year-end displacement stocks; examine geographic patterns; and document data-quality limitations.

> **Important:** This is descriptive analysis of two different datasets. It does not estimate all deaths, establish causation, make legal determinations, or identify victims' religion.

## Research questions

1. How have UCDP-recorded organized-violence events and estimated direct fatalities changed from 2015 to 2025?
2. How do these trends sit alongside UNHCR's reported forced-displacement stocks?
3. What can these data contribute to humanitarian monitoring and resource-allocation discussions—and what can they not tell us?

## Data sources

- **UCDP GED Global v26.1:** georeferenced organized-violence events with at least one direct death, including low, best and high event fatality estimates. Country refers to where an event occurred, not an actor's nationality.
- **UNHCR Refugee Data Finder / Refugee Statistics API:** year-end stocks by country of origin, including refugees, asylum-seekers, IDPs of concern to UNHCR and other people in need of international protection (OIP).

These sources measure different things. UCDP events are recorded in the country where they took place; UNHCR data are population stocks associated with a country of origin.

See [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) and [docs/METHODS.md](docs/METHODS.md).

## Reproduce the analysis

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

Download **UCDP GED Global v26.1** from the official UCDP website. Place the ZIP or CSV in `data/raw/`; the filename must contain `ged` (case-insensitive). Then run:

```bash
python analysis.py
```

The script attempts to retrieve UNHCR data from the [Refugee Statistics API](https://api.unhcr.org/docs/refugee-statistics.html) and caches the response locally. If that request fails, UCDP outputs are still generated. The manual CSV fallback is included but has not been validated against every current UNHCR export format.

## Generated outputs

- `data/processed/ucdp_yearly.csv`
- `data/processed/top_events_peak_years.csv`
- `data/processed/unhcr_displaced_by_origin.csv` (if UNHCR retrieval succeeds)
- `data/processed/merged_violence_displacement.csv` (if UNHCR retrieval succeeds)
- Charts in `figures/`
- `report/RESULTS.md`, `report/report_draft.md` and `report/linkedin_post_draft.md`

Generated files are ignored by Git. Review all outputs and edit interpretation manually before sharing.

## Interpretation and limitations

- UCDP records qualifying events and estimated direct deaths in those recorded events. It does not measure all mortality, indirect deaths, or violence not captured in the dataset. Do not describe these estimates as a documented lower bound on total deaths.
- Reporting access, source coverage, event identification and coding precision can change over time. No qualifying record in a country-year is not proof that no violence occurred.
- Low/best/high sums are event-estimate ranges, not statistical confidence intervals. The script flags unusual estimate ordering rather than silently deleting records.
- The exact-date/high-clarity subset excludes less precisely dated or aggregated records. It is a robustness comparison, not a definitive alternative total.
- UCDP annual event/death measures are flows during a year. UNHCR displacement measures are year-end stocks. They are not interchangeable; displacement can also have causes other than conflict.
- UNHCR's IDP figures cover people counted by UNHCR, not necessarily all IDPs nationally. Definitions and coverage can change.
- Neither source records victims' religion. This project cannot support claims about religious targeting.
- UCDP event coding is not a legal classification and does not determine genocide, war crimes or other legal conclusions.

## Attribution and licensing

The MIT licence applies only to original project code and documentation authored for this repository. It does not relicense UCDP or UNHCR data. Check current provider terms before redistributing data.

This is an independent personal project, not sponsored, approved or endorsed by UCDP, Uppsala University, UNHCR or any university.

## Author

Created by Adonai Mbuga as an independent learning and research project.
