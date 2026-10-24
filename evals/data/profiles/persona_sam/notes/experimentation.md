# Experimentation Practice

## How We Ran A/B Tests

At Brightbasket I became the go-to person for product experiments. Before I joined, tests were launched without a planned sample size and stopped whenever the result looked good, which led to several changes that later showed no effect. I wrote a short guide and a calculator notebook covering the minimum detectable effect, the sample size needed for the main metric, and how long a test has to run to cover full weekly cycles.

Every test now has a one-page plan agreed before launch: the hypothesis, one primary metric, guardrail metrics such as refund rate and delivery delays, and the decision rule. Analysis uses a two-sided test on the primary metric with a CUPED adjustment based on pre-period spend, which reduced the variance enough to shorten typical tests from four weeks to under three. I also added a sample ratio mismatch check, which caught a broken assignment on the mobile app twice.

## Notable Results

The most useful test changed the order of delivery slots on the checkout page. Showing cheaper slots first raised conversion by 1.8% without hurting delivery capacity. A pricing test on the delivery fee threshold showed the opposite of what the team expected: lowering the threshold increased orders but decreased average basket value enough that revenue per visitor fell, so we did not ship it.

## What I Learned

The hard part of experimentation is rarely the statistics. It is agreeing on the metric before seeing the data and having the discipline to accept a null result. Writing the plan down first did more for the quality of decisions than any change to the analysis method.
