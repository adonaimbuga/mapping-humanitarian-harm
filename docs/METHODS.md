# Methods and reproducibility

## Scope and sources

Three countries (Nigeria, Sudan and Ethiopia), calendar years 2015–2025. UCDP GED v26.1 records qualifying organized-violence events and estimates direct fatalities. UNHCR statistics report selected year-end displaced-population stocks by country of origin. These are related contextually but are not a shared event-level dataset.

## Processing

1. Load the GED CSV or ZIP and validate required columns.
2. Filter events to the three event-location countries and study years.
3. Flag duplicate IDs and unusual low/best/high ordering.
4. Aggregate event counts and low/best/high fatality estimates by country and year.
5. Construct a strict subset where `date_prec == 1` and `event_clarity == 1`.
6. Retrieve UNHCR data by country of origin and year, cache locally, and aggregate selected population categories.
7. Generate tables, figures and draft reporting text.

## Analytical choices

- The strict subset is a robustness comparison. It excludes less precise and aggregated reports; do not present it as a definitive alternative count.
- UCDP low/best/high estimates are summed as supplied. Their range is not a statistical confidence interval.
- Geographic density figures use `where_prec <= 2`, limiting the map to point or within-25-km locations.
- Administrative heat maps use the 12 most frequently represented first-order administrative divisions in each country.
- Correlations between annual deaths and annual change in displacement stocks are exploratory, based on few annual observations and different measurement concepts. They do not establish causation.
- A zero in the completed country-year grid means no qualifying record was found in this filtered GED extract, not that no violence took place.

## Reproduction

See the root README. Download UCDP GED Global v26.1 separately and place the ZIP or CSV in `data/raw/`. The script attempts to retrieve UNHCR data from its public API. Network access is needed for the first retrieval unless a local cache or manual export is available.

## Attribution and data handling

No raw datasets are committed. Check current provider terms before downloading, caching, redistributing or republishing data. UCDP GED v26.1 is identified as CC BY 4.0 with attribution. The repository's MIT licence applies only to original project code and documentation, not third-party datasets.
