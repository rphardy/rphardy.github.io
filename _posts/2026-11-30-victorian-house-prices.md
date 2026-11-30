---
layout: post
title: Mapping Victorian House Price Movements With Visible Data Quality
image: /posts/vic-house-prices-overview.png
tags: [Python,SQL,Power BI,Spatial Data,Data Quality]
---

Public property sales statistics are widely used, but they are published as suburb medians with quality flags, and they don't line up neatly with statistical areas. This project turns them into an area-level view of house price movements from 2015 to 2025, and keeps the data quality visible at every step.

# Table of contents

- [00. Project Overview](#project-overview)
  * [Context](#overview-context)
  * [Actions](#overview-actions)
  * [Results](#overview-results)
  * [Growth/Next Steps](#overview-growth)
  * [Key Definitions](#overview-definition)
- [01. Data Overview](#data-overview)
- [02. Cleaning & Data Quality Rules](#cleaning)
- [03. Matching Suburbs to ABS Geography](#spatial-join)
- [04. Building the Price Index](#index)
- [05. The Dashboard](#dashboard)
- [06. Limitations](#limitations)

---

# Project Overview {#project-overview}

### Context {#overview-context}

Victoria's Valuer-General publishes the Victorian Property Sales Report as open data. The suburb file gives a median house price for each suburb and year, along with symbols that mark unreliable values. Anyone wanting to compare areas has three problems: the values need cleaning, the suburbs need assigning to standard areas, and any area-level figure needs a clear statement of how much data sits behind it.

This is a self-directed project using public data. The price index it produces is illustrative, and is not a statutory valuation or indexation product.


### Actions {#overview-actions}

I built a three-stage pipeline in Python and SQL, then presented the results in Power BI:

1. **Cleaning:** loaded the sales files, converted text-typed prices to numbers, and applied the data provider's quality flags.
2. **Spatial matching:** matched 797 sales suburbs to ABS suburb boundaries and assigned each to a Statistical Area Level 2 (SA2) and a Local Government Area (LGA) using area overlap.
3. **Indexing:** built a chain-linked house price index by SA2 and LGA, with a confidence rating for each SA2.
4. **Dashboard:** four pages covering an overview map, trends, data quality and method.

I used Claude (Anthropic) to help draft the code and dashboard layout. I ran each stage on my own machine in Spyder (IDE), checked the outputs against published figures, and built the dashboard in Power BI.


### Results {#overview-results}

| Measure | Result |
|---|---|
| Sales suburbs matched to an ABS suburb | 766 of 797 (96%) |
| SA2s with a complete 2015 to 2025 index | 412 (High confidence 9, Medium 38, Low 365) |
| LGAs with a complete index | 66 of 79 |
| Victoria-wide index, 2025 (2015 = 100) | 176.8 |

The Victoria-wide index rises 76.8% over the decade, while the published statewide median rose 52%. The gap is a weighting difference. The published figure reflects where sales occur, while this index gives every suburb equal weight. (A direct comparison of each suburb's 2015 and 2025 medians gives 78.4%, which confirms the chaining isn't the cause.)

Most SA2 estimates rest on only one or two suburbs, so the dashboard flags these by a confidence scale, and the LGA view is the more robust.


### Growth/Next Steps {#overview-growth}

- Resolve the suburbs that were unmatched by mapping them to their parent suburbs, flagged as lower confidence.
- Repeat the matching with the newer ABS boundary edition.
- Use unit-record sales and a repeat-sales method to control for property mix.
- Weight suburbs by sales volume, so area figures are comparable with published medians.


### Key Definitions {#overview-definition}

- **^ (low sales):** fewer than 10 sales in that year. Kept in the data, flagged, and excluded from the index.
- **\* (carried forward):** a value carried forward (imputed) from the previous year because there were zero sales. Not an observation, and excluded.
- **Preliminary 2026:** a partial-year figure based on few sales. Stored separately and excluded.
- **Confidence:** the fewest suburbs behind an area's estimate in any year. High is 5 or more, Medium 3 to 4, Low 1 to 2, and None means no complete 2015 to 2025 index could be calculated.

---


# 01. Data Overview {#data-overview}

| Source | Content | Licence |
|---|---|---|
| Victorian Property Sales Report, median house by suburb | Annual median house price by suburb, 2015 to 2025, plus preliminary 2026 | CC BY 4.0 |
| Victorian Property Sales Report, yearly summary | Quarterly regional medians, Oct-Dec 2024 to Jan-Mar 2026 | CC BY 4.0 |
| ABS ASGS Edition 3 (2021) | Suburbs and Localities, SA2 boundaries | CC BY 4.0 |
| ABS Local Government Areas 2025 | LGA boundaries | CC BY 4.0 |

Symbol definitions come from the explanatory notes of the Valuer-General's *A Guide to Property Values, January to December 2025*.

---

# 02. Cleaning & Data Quality Rules {#cleaning}

The suburb file stores about 4,750 prices as text, uses "-" for missing values, and intersperses flag columns between the years. After cleaning, the 797 suburbs yield 8,618 usable cells, 875 flagged as low sales, 11 carried forward and 60 missing, which leaves 8,251 cells eligible for the index.

The preliminary 2026 column stood out and was excluded based on 398 of its 765 values carrying the low-sales flag, and flagged values swinging much more against 2025 than unflagged ones.

The script also logs 151 year-on-year swings of more than 40% for review, and 41 of them involve a low-sales cell.

---

# 03. Matching Suburbs to ABS Geography {#spatial-join}

Names were matched in steps: exact, then a unique base name once bracketed text is ignored, then the base name plus the council shown in brackets in the sales data. Each matched suburb was assigned the SA2 and LGA with the largest overlapping area, after projecting to an equal-area coordinate system.

| Match method | Suburbs |
|---|---|
| Exact | 593 |
| Base name, unique | 166 |
| Base name plus council | 7 |
| Unmatched | 30 |
| Ambiguous | 1 |

Many unmatched names looked like sub-areas of larger suburbs, for example Coburg East and Kew North. The data provider uses gazetted neighbourhoods and localities, which the 2021 ABS suburb file may not include. I have reported these suburbs and left them unassigned, instead of guessing. 54 suburbs are flagged because no single SA2 holds 60% of their area.

---

# 04. Building the Price Index {#index}

The data are suburb medians, with no unit-record sales, so a repeat-sales index isn't possible. Instead I used a matched-pair index:

1. For each suburb and year, take the log change in median price, only when both years are reliable.
2. For each area and year, take the median of its suburbs' changes. LGAs need at least 3 suburbs. SA2s need only 1, because most are small. To account for this, each SA2 gets a confidence rating based on the number of suburbs that the change rests on.
3. Plot the yearly changes from 100 in 2015.

---

# 05. The Dashboard {#dashboard}

![Overview page](/img/posts/vic-house-prices-overview.png)

The overview page shows the Victoria-wide index, a map of growth by SA2 (bubble size shows how many suburbs sit behind each estimate) and growth by LGA.

![Trends page](/img/posts/vic-house-prices-trends.png)

The trends page lets a reader compare LGAs against the Victoria-wide index.

![Data quality page](/img/posts/vic-house-prices-data-quality.png)

The data quality page shows the share of values by status for each year, how suburb names were matched, and the list of suburbs that weren't.

![Methods and caveats page](/img/posts/vic-house-prices-methods-caveats.png)

---

# 06. Limitations {#limitations}

- Medians only: no adjustment for property type or mix.
- Equal-weight by suburb, so the Victoria-wide figure is not comparable with the published statewide median.
- Most SA2 estimates rest on one or two suburbs and should be read as indicative.
- About 4% of suburbs are unmatched to ABS geography.
- Suburb and SA2 boundaries are from 2021 and LGA boundaries from 2025, so some areas may not line up exactly.

Code and full write-up: [GitHub repository](https://github.com/rphardy/victorian-house-price-pipeline).

Data: contains data from Valuer-General Victoria and the Department of Transport and Planning (CC BY 4.0) and the Australian Bureau of Statistics (CC BY 4.0).
