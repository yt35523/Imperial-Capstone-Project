Black-Box Optimisation (BBO) Capstone

Project status: Week 10 query stage; actual results available through Week 9.

1. Project overview

This repository documents my work on the Black-Box Optimisation Challenge as part of my machine learning programme. The objective is to maximise eight unknown numerical functions. I can choose the inputs and observe the corresponding outputs, but I do not know the mathematical expressions behind the functions. I have only one opportunity per function each week to test my ideas.

What I find particularly interesting about this challenge is its relevance to my professional experience in financial services and product management. We often need to make decisions without fully understanding the relationships between all the variables involved. For example, when trying to optimise the cost of a card benefit such as airport lounge access, we need to consider customer behaviour, seasonality, product features and external factors. Testing every possible combination is not practical. Although the capstone functions are much simpler than such a business problem, the principles of learning from limited observations and deciding what to test next are relevant.

My objective has therefore been not only to achieve better numerical results but also to understand which optimisation techniques work, when they fail and how I can explain the decisions they support.

2. Data and problem definition

Each function takes a vector of continuous inputs between 0 and 1 and returns a single numerical output. The objective is maximisation, including for functions whose outputs are negative.

| Function | Input dimensions | Initial observations | Observations through Week 9 |
|---|---:|---:|---:|
| F1 | 2 | 10 | 19 |
| F2 | 2 | 10 | 19 |
| F3 | 3 | 15 | 24 |
| F4 | 4 | 30 | 39 |
| F5 | 4 | 20 | 29 |
| F6 | 5 | 20 | 29 |
| F7 | 6 | 30 | 39 |
| F8 | 8 | 40 | 49 |
| Total | | 175 | 247 |

The original data were provided as NumPy input and output arrays. I supplement them with the actual inputs and outputs from each weekly round. The portal requires a hyphen-separated sequence of coordinates, each specified to six decimal places. For example, my Week 9 query for F1 was:

```text
0.706800-0.713200
```

The corresponding output was `1.126228294914872e-9`.

I have 72 completed weekly evaluations in addition to the 175 initial observations. The eight Week 10 queries have been prepared, but their actual outputs are not yet available in this documentation. I do not include predicted outputs in the observed dataset.

More information about the data, its collection and limitations is available in the [Dataset Datasheet](DATASHEET.md).

3. How my approach evolved

At the beginning of the project I relied relatively heavily on examining the initial observations and identifying promising directions. As the course progressed, I started using more structured approaches to query selection. One of my main learnings has been that increasing model complexity does not necessarily lead to better optimisation results, particularly when the amount of data is so limited.

| Rounds | Approach | Main learning |
|---|---|---|
| 1–2 | Initial exploration, simple trends and manual selection | Relationships observed in a small sample can be misleading. |
| 3 | Gaussian Process (GP) surrogates and acquisition functions | Model uncertainty can help decide where to search next. |
| 4–6 | Small neural-network experiments, gradients and function-specific local search | Gradients help explain model sensitivity but do not guarantee improvement in the true function. |
| 7–8 | Hyperparameter tuning and comparison of surrogate models | The choice of kernel and other settings can materially influence recommendations. |
| 9–10 | GP ensembles, more conservative local search and manual refinement where appropriate | Combining models can reduce reliance on one configuration, but shared assumptions and limited data remain a problem. |

I have considered Expected Improvement, Probability of Improvement and Upper Confidence Bound as ways to balance exploration and exploitation. I also considered SVM classification as a way of distinguishing promising regions from less promising ones. However, classification does not replace a surrogate that predicts a continuous output and provides uncertainty estimates.

For neural-network experiments, I focused on small fully connected networks rather than architectures designed for images or text. With relatively few observations, a larger network would introduce additional risk of overfitting.

4. Current optimisation strategy

My preferred approach at Week 10 is an adaptive combination of Gaussian Process models and manual judgment. I model each function separately because the dimensions, output scales and observed behaviour differ.

The workflow is to combine the initial observations with completed weekly evaluations, compare surrogate configurations, assess their predictions against earlier outcomes in chronological order, and use the models to identify promising new points. I then consider the historical performance of each function before deciding on the final query.

The Week 10 analysis notes record a comparison of 16 GP configurations for each model-guided function, using RBF and Matérn kernels, four length scales and two noise assumptions. The selection procedure described in those notes uses the four most recent observations for sequential validation and combines predictions from three selected configurations. I favour predicted performance while allowing some exploration through an uncertainty bonus.

I do not apply the same strategy to every function. For F1 and F5, small manual adjustments have produced consistent recent improvements, so I have continued with that approach. For F2 and F3, I have returned towards historically successful regions. For F4 and F6, I am investigating areas associated with stronger earlier results. For F7 and F8, I am concentrating on the regions that produced new records in Week 9.

I have recorded the Week 10 model predictions separately so that I can compare them with actual results when they become available. The full strategy and its assumptions are described in the [Model Card](MODEL_CARD.md). The exact executable Week 10 run and all its settings still need to be consolidated and verified for full reproducibility.

5. Results and what I learned

My primary performance measure is the best actual output observed for each function. I also compare each weekly result with the previous round and track new historical bests. I do not average the raw outputs across functions because their scales differ considerably.

| Function | Best initial output | Week 9 output | Best observed through Week 9 | Best round |
|---|---:|---:|---:|---:|
| F1 | 7.711e-16 | 1.126228e-9 | 1.126228e-9 | 9 |
| F2 | 0.611205 | 0.583264 | 0.728724 | 5 |
| F3 | -0.034835 | -0.008772 | -0.005100 | 8 |
| F4 | -4.025542 | 0.410231 | 0.510731 | 4 |
| F5 | 1088.859618 | 4440.526746 | 4440.526746 | 9 |
| F6 | -0.714265 | -0.354888 | -0.354238 | 7 |
| F7 | 1.364968 | 2.716138 | 2.716138 | 9 |
| F8 | 9.598482 | 9.981955 | 9.981955 | 9 |

Values are rounded for readability. These are observed results, not estimates of the true global maxima.

By Week 9 I had improved on the initial best output for all eight functions. In Week 9 alone, seven functions improved compared with Week 8 and four achieved new historical bests. I find this encouraging, although it does not prove that the ensemble is superior to other optimisation approaches.

A few examples illustrate why I have adapted my strategy to individual functions:

- F5: The output increased from about 1,841 in Week 1 to 4,440.526746 in Week 9. However, the gains after Week 5 have been very small. This is a good example of diminishing returns.
- F3: After several disappointing rounds, the output improved to -0.005100 in Week 8, but declined again in Week 9. This reminded me that even a promising region can be difficult to model reliably.
- F4: The best result of 0.510731 was achieved in Week 4. The recovery from 0.100032 in Week 8 to 0.410231 in Week 9 was encouraging, but I have not yet exceeded the earlier best.
- F7 and F8: Both reached new historical bests in Week 9. Their higher dimensionality makes it particularly important not to confuse successful local optimisation with understanding the entire function.

6. Repository structure

I have organised the repository to keep data, results, code and documentation separate. The structure below follows the original project repository, with the two new documentation files added at the root level.

```text
bbo-github-starter/
├── README.md
├── DATASHEET.md
├── MODEL_CARD.md
├── requirements.txt
├── .gitignore
├── data/
│   └── initial/
│       ├── function_1_inputs.npy
│       ├── function_1_outputs.npy
│       └── ... (matching files for F2–F8)
├── results/
│   ├── initial_summary.csv
│   └── query_history.csv
├── scripts/
│   └── inspect_data.py
├── notebooks/
│   └── README.md
└── docs/
    └── methodology.md
```

The initial data and summary provide the starting point for the analysis. The query history is intended to record the weekly experiments. Scripts are for reusable code, notebooks for exploratory analysis, and the methodology document for additional technical notes.

The two new documents serve different purposes:

- [Dataset Datasheet](DATASHEET.md): explains where the data come from, what they contain, how they are collected, how they should be used and where gaps exist.
- [Model Card](MODEL_CARD.md): explains how the optimisation approach makes decisions, how it has evolved, its performance and its limitations.

The latest results in this README reflect my working project history. The original repository CSV and scripts may still reflect earlier rounds and need to be synchronised with that history. I do not claim that the repository already contains every experiment or the complete executable optimisation workflow.

7. How to use the repository

The original repository includes a Python script for inspecting the initial data and calculating baseline summaries. To run it, use Python 3.10 or later and open a terminal in the repository root. Creating a virtual environment is recommended.

```bash
python -m pip install -r requirements.txt
python scripts/inspect_data.py
```

The script reads and summarises the initial datasets; it does not automatically retrain every model, generate all historical queries or submit them to the capstone portal. If course data cannot be redistributed, authorised users will need to obtain the original files from the course and place them in the expected directories before running the script.

My main technical tools are NumPy for numerical data, pandas for recording results, scikit-learn for Gaussian Processes and other models, and SciPy for numerical optimisation. PyTorch is an option for further neural-network experiments. I prefer to keep the software architecture relatively simple given the size and educational purpose of the project.

8. Assumptions, limitations and reproducibility

One of my key assumptions is that observations close to successful inputs are likely to provide useful information about the function. GP kernels also encode assumptions about the relationship between distance and output similarity. These assumptions may be wrong if a function has sharp changes or isolated regions of high performance.

Another limitation is the way the data are collected. My later queries increasingly concentrate around successful regions, so the dataset is not a representative random sample of the entire search space. This can help exploitation but may prevent me from discovering better regions elsewhere. The problem is particularly significant for higher-dimensional functions.

I also recognise that combining several models does not remove uncertainty. They learn from the same limited observations, and their agreement does not guarantee correctness. The small validation window and manual selection of local search regions introduce additional limitations.

For another researcher to reproduce my decisions, the reasoning in this README is not sufficient on its own. They would need the complete dataset snapshot, exact code, dependency versions, random seeds, kernel and noise settings, any target transformations, validation criteria and candidate-selection rules. I have made progress in documenting these decisions, but there is still work to do to make the full process reproducible.

9. Responsible use and data sharing

This is an educational numerical benchmark, not a model trained on customer data or validated for production use. The results should not be interpreted as evidence that the same approach will perform equally well on real business problems. In financial services, for example, I would also need to consider data quality, fairness, privacy, operational risks and the consequences of incorrect recommendations.

The original datasets belong to the course materials. Before distributing them publicly, I need to confirm the applicable course terms. If redistribution is not permitted, the public repository should contain the permitted documentation and code, with instructions for authorised users to obtain the data separately. Public access to the repository does not itself grant permission to redistribute course materials.

10. Next steps

My immediate priorities are to record the actual Week 10 outputs when available, compare them with the predictions recorded before evaluation, and update the performance summary and supporting documentation. I also need to synchronise the repository query history with the verified working history and consolidate the model training and query-selection code with its exact settings.
