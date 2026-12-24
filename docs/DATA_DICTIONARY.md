# Data dictionary

Field definitions below summarize the variables used by the script. Consult the original provider codebook/API for full definitions.

## UCDP GED v26.1

| Field | Meaning |
|---|---|
| `id` | Persistent event identifier. |
| `year` | Event year. |
| `country` | Country where the event took place, not an actor's nationality. |
| `type_of_violence` | 1 = state-based conflict; 2 = non-state conflict; 3 = one-sided violence (organized armed actor against civilians). |
| `best` | Best estimate of total event fatalities. |
| `low` / `high` | Lowest-reliable / highest-reliable event fatality estimates; not statistical confidence intervals. |
| `deaths_civilians` | Best estimate of civilian deaths under UCDP's definition; not a legal determination. |
| `event_clarity` | 1 = event fully identifiable from reporting; 2 = source aggregates totals over a longer period that cannot be split into separate events. |
| `date_prec` | 1 = exact day; 2 = within 2–6 days; 3 = week; 4 = month; 5 = within a year. |
| `date_start` / `date_end` | Earliest / latest possible event date. |
| `where_prec` | 1 = exact location; 2 = within 25 km; 3 = ADM2; 4 = ADM1; 5 = linear/fuzzy feature; 6 = country only; 7 = international waters/airspace. |
| `adm_1` | First-order administrative division. |
| `latitude` / `longitude` | WGS84 decimal-degree coordinates; precision depends on `where_prec`. |
| `dyad_name` | Two parties involved in the event, as coded by UCDP. |

The UCDP event definition concerns the use of armed force by an organized actor against another organized actor or civilians, resulting in at least one direct death at a specific place and date. See the official codebook for full criteria and exceptions.

### Project-derived fields

- `clean`: `date_prec == 1` and `event_clarity == 1`. A strict robustness subset defined by this project, not an official UCDP quality rating.
- `events`: count of qualifying event records per country-year.
- `deaths_best`, `deaths_low`, `deaths_high`: sums of event-level UCDP estimates per country-year.
- `deaths_best_clean`: sum of best estimates for events in the strict subset.

A zero in the completed country-year grid means no qualifying event records were present in the filtered dataset. It is not evidence that no violence occurred.

## UNHCR Refugee Statistics

| Field | Meaning |
|---|---|
| `year` | Year of reported population stock (typically year-end here). |
| `coo_iso` | Country-of-origin code. |
| `refugees` | Refugees, including refugee-like situations, under UNHCR's mandate. |
| `asylum_seekers` | Asylum-seekers recorded by UNHCR. |
| `idps` | Internally displaced people of concern to UNHCR; not necessarily the full national IDP total. |
| `oip` | Other people in need of international protection. |

Project-derived `displaced_total` sums these four categories. `displaced_change` is the year-on-year difference in reported stock; it is not identical to new displacement or returns.

Consult the [UNHCR Refugee Data Finder](https://www.unhcr.org/refugee-statistics/) and [API documentation](https://api.unhcr.org/docs/refugee-statistics.html) for definitions and coverage.
