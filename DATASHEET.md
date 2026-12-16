Dataset datasheet — Black-Box Optimisation Challenge

1. Motivation

I developed this dataset as part of my machine learning capstone project. The objective is to maximise eight unknown numerical functions with a limited evaluation budget. Their mathematical expressions are not available to me. The dataset supports learning about function behaviour, fitting surrogate models, selecting new queries and assessing optimisation progress.

2. Composition

The dataset combines course-provided initial observations and my weekly query history. Each observation consists of an input vector and its corresponding scalar function output. The input coordinates lie in [0, 1]. The functions have different dimensions and output scales and are modelled separately.

| Function | Dimensions | Initial observations | Observed through Week 9 | After Week 10 results |
|---|---:|---:|---:|---:|
| F1 | 2 | 10 | 19 | 20 |
| F2 | 2 | 10 | 19 | 20 |
| F3 | 3 | 15 | 24 | 25 |
| F4 | 4 | 30 | 39 | 40 |
| F5 | 4 | 20 | 29 | 30 |
| F6 | 5 | 20 | 29 | 30 |
| F7 | 6 | 30 | 39 | 40 |
| F8 | 8 | 40 | 49 | 50 |
| Total | — | 175 | 247 | 255 |

The original archive (`initial_data.zip`) contains two NumPy arrays per function (`initial_inputs.npy` and `initial_outputs.npy`), stored as float64. Inputs have shape (n, d) and outputs have shape (n,). My weekly history uses CSV fields for function, week, input and output, with an optional row index. Portal inputs use hyphen-separated coordinates specified to six decimal places.

There are 72 completed weekly evaluations through Week 9, in addition to the 175 initial observations. Eight Week 10 queries have been proposed; their outputs are not yet available in this documentation snapshot and are excluded from training and performance reporting.

The main gap is coverage of the search space rather than a known missing coordinate. Sampling is increasingly concentrated around successful regions, particularly for F1 and F5. The original sampling method is not documented in the materials available to me. The data contain numerical benchmark observations rather than personal or demographic information.

3. Collection process

The initial observations were supplied by the course. Over ten weekly rounds I selected one query per function, using only information available at the time. The course portal evaluates the submitted points and returns numerical outputs. I record the actual submitted coordinates and returned outputs rather than substituting model predictions.

My approach evolved from exploratory queries and Gaussian Process (GP) surrogates to more targeted searches, informed by neural-network experiments, hyperparameter tuning and comparison of surrogate models. Later rounds placed greater emphasis on local exploitation and model agreement. For Week 10, F1 and F5 were selected through manual local refinement; the remaining functions used model-guided recommendations.

This is adaptive sampling, not an independent random sample. Earlier outcomes influence later inputs, creating a concentration of observations near promising regions. Failed queries are retained because they provide useful information about function behaviour.

4. Preprocessing and uses

The input domain is already bounded, so additional input scaling is not inherently necessary. Weekly input strings are parsed into numerical vectors and matched to their corresponding function and output. I preserve the original output values, including negative values and very small values such as those for F1. I keep raw observations separate from any model-specific transformations or predictions.

Before fitting a model, the intended checks are dimensionality, valid coordinate ranges, finite values, input-output alignment and duplicate records. Any model-specific target scaling, if used, should be documented with its inverse transformation. I do not treat unevaluated candidates as observations or fill missing outputs with estimates.

The intended uses are educational black-box optimisation, surrogate modelling, comparison of search strategies and analysis of progress under a limited query budget. The data are not suitable for drawing conclusions about real customers, estimating causal relationships, validating production systems or claiming that the global optimum has been found. Outputs from different functions should not be directly averaged as a performance measure because their scales differ.

5. Distribution and maintenance

The original data and official evaluations are supplied through the course environment. This datasheet and the model card are intended for my public capstone GitHub repository. The underlying course data should only be redistributed if the course terms permit it; public repository access does not itself grant a licence to redistribute course materials. No separate dataset licence has been verified.

I maintain the query history and documentation. New results should be appended after checking them against the portal, with earlier submissions preserved. Corrections should be documented rather than silently overwriting the historical record. The datasheet should be updated when Week 10 results arrive or when the data format, collection process or usage conditions change.

