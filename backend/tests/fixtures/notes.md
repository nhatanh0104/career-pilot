# Shipment Search Project

## Overview

At Harbor Freight Analytics, customer support agents needed to find shipments by partial addresses, container numbers and free-text notes written by dispatchers. The old search ran LIKE queries over a single table and regularly timed out during the morning peak. I owned the redesign from the first prototype to the production rollout, working with one product manager and the support team lead.

## Architecture and Rollout

The core decision was to stay inside PostgreSQL instead of adding Elasticsearch. We already ran Postgres 14 on RDS, the data set was about 3 million rows, and the team had no one with experience operating a search cluster. I added a generated tsvector column that combined the address fields, the container number and the dispatcher notes, with different weights so that container numbers ranked above words in free-text notes. A GIN index on that column made most queries use an index scan instead of a sequential scan.

Container numbers needed special handling. They look like ABCU1234567, and the default English text search configuration split them in unhelpful ways. I added a second, simple-configuration tsvector just for identifiers and queried both columns, merging the results in SQL. This fixed the most common support complaint, which was that pasting an exact container number returned nothing useful.

The rollout happened in three stages. First, the new search ran in shadow mode: every request went to both the old and the new implementation, and we logged the differences without showing the new results to users. This surfaced two bugs in how we normalized address abbreviations. Second, we enabled the new search for the support team lead and two volunteers for a week and collected feedback in a shared document. Third, we switched everyone over behind a feature flag that could be turned off in seconds.

Performance work took longer than expected. The first version had a p95 latency of around 900 ms because the ranking function was evaluated for every matching row before sorting. I rewrote the query to filter with the index first, limit the candidate set to 200 rows, and only then compute the rank. I also added a partial index for shipments from the last 90 days, since almost all searches targeted recent shipments. After these changes, p95 latency dropped to 220 ms and the database CPU during the morning peak fell by about a third.

For monitoring, I added structured logs with the query shape, result count and latency for every search, and a dashboard showing zero-result searches per day. Zero-result searches turned out to be the most useful signal: each spike pointed to a new kind of input we did not normalize yet, such as postcodes written with or without a space.

Testing relied on a fixed set of 150 real support queries that the team lead collected from chat transcripts. For each query, support agents marked which shipments they expected to see in the first five results. I ran this set against every query change and tracked how many queries had at least one expected shipment in the top five. The number went from 61 percent with the old LIKE search to 93 percent at launch, and it became the gate for any later change to the ranking weights.

Cost was the last argument against a dedicated search cluster. A managed Elasticsearch domain sized for our traffic would have added roughly 900 dollars per month plus the work of keeping two data stores in sync. The Postgres approach added one generated column, two indexes and a small increase in storage, and it kept search results transactionally consistent with the shipment records, so agents never saw a shipment that had already been cancelled.

## Lessons

Measure zero-result queries from day one; they show what users expect search to do.
