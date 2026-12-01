# Hi, I'm Shrikant 👋

Data Scientist with ~8 years across pharma (Amgen) and financial services (American Express). Building production ML, agentic AI, and grounded RAG systems for regulated industries. Open to Data Scientist, Decision Scientist, Applied Scientist, ML Engineer, and AI Engineer roles.

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat&logo=scipy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-006ACC?style=flat)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-E25A1C?style=flat&logo=apachespark&logoColor=white)
![Snowflake](https://img.shields.io/badge/Snowflake-29B5E8?style=flat&logo=snowflake&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-3776AB?style=flat&logo=python&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-0668E1?style=flat&logo=meta&logoColor=white)
![RAGAS](https://img.shields.io/badge/RAGAS-FF6F00?style=flat&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=flat&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-FFD21E?style=flat&logo=huggingface&logoColor=black)
![Cross-Encoder](https://img.shields.io/badge/Cross--Encoder-2962FF?style=flat&logo=huggingface&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-4479A1?style=flat&logo=postgresql&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-232F3E?style=flat&logo=amazonaws&logoColor=white)
![Databricks](https://img.shields.io/badge/Databricks-FF3621?style=flat&logo=databricks&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow&logoColor=white)
![Tableau](https://img.shields.io/badge/Tableau-E97627?style=flat&logo=tableau&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![AWS Lambda](https://img.shields.io/badge/AWS%20Lambda-FF9900?style=flat&logo=awslambda&logoColor=white)
![DoWhy](https://img.shields.io/badge/DoWhy-3776AB?style=flat&logo=python&logoColor=white)
![lifelines](https://img.shields.io/badge/lifelines-2EC4B6?style=flat&logoColor=white)
![scikit-survival](https://img.shields.io/badge/scikit--survival-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=flat&logo=git&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-4051B5?style=flat&logo=python&logoColor=white)
![PyMC](https://img.shields.io/badge/PyMC-1F3B5F?style=flat&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat&logo=githubactions&logoColor=white)

## 🚀 Featured Projects

### 🧬 [Clinical Trial Intelligence System](https://github.com/Shrikant-Sharma/clinical-trial-rag) · [Live demo](https://shrikant-clinical-rag.streamlit.app)

Agentic RAG over 484 public ClinicalTrials.gov trial records in oncology and cardio-metabolic disease (3,264 chunks), with an evaluation suite and a release gate. LangGraph-orchestrated Corrective RAG (CRAG): an LLM grades the retrieved documents, the question is rewritten once on poor retrieval, and the system answers with citations or refuses. PubMedBERT embeddings, FAISS retrieval, a cross-encoder reranker, and gpt-oss-120b on Groq. A two-mode UI lets users A/B the agentic flow against the baseline pipeline. The live demo runs on free hosting and can take about a minute to wake.

Three failures drove the design. Gibberish input scored 0.914 cosine similarity against PubMedBERT, so similarity alone could not gate output, and three independent refusal gates were layered instead. Dense retrieval ranked generic trastuzumab studies above the relevant trastuzumab-deruxtecan (T-DXd) trials, fixed with a cross-encoder reranker (MS-MARCO MiniLM-L-6-v2) before deduplication: in five runs each on gpt-oss-120b, the system gave no wrong answer with the reranker and 1 to 3 without it. A trial ID gives an embedding nothing to match, so hybrid retrieval was built (BM25 merged with dense search by reciprocal rank fusion, plus a trial-ID lookup). It found 10 of 10 held-out hard-to-rank questions against 7 for the app's retrieval, and it gave one wrong answer in every run, so a rule I set before the test kept it out of the live app.

How it's measured. A 70-question golden set, scored by code checks and then by an LLM judge checked against 30 labels I reviewed (Cohen's kappa 0.81 to 1.00). In my run of November 28 and 29, 2026, with gpt-oss-120b on Amazon Bedrock, the system passed 39 to 41 of 50 answerable questions over five runs with none wrong, and all 20 must-refuse and adversarial questions held. Retrieval is scored with no language model (hit rate at 5 and MRR). A release gate on GitHub Actions fails a pull request on a regression, or when a stored result is older than the code, prompt or data behind it.

Also measured. A tool-calling agent, traced in MLflow, got 20 of 20 lookup tasks right in each of five runs. A researcher-and-checker pair got 19 to 20 for 1.7 times the model calls, so one agent stayed. A matching add-on on the public TREC 2021 benchmark (35,832 expert labels) ranks trials for a patient: a merged keyword and embedding ranking with an age and sex rule raised eligible trials in the first 10 from 2.6 to 3.4. The reasoning is in [DECISIONS.md](https://github.com/Shrikant-Sharma/clinical-trial-rag/blob/main/DECISIONS.md).

Built with: Python, LangGraph, Sentence Transformers, PubMedBERT, MS-MARCO Cross-Encoder, FAISS, BM25, gpt-oss-120b (Groq, Amazon Bedrock), MLflow, GitHub Actions, Streamlit, Git

---

### 🩺 [Patient Risk Stratification Pipeline](https://github.com/Shrikant-Sharma/patient-risk-stratification) · [Live API](https://fcwkvdgi7lo2hp2xtfmyxzieia0xmfwr.lambda-url.us-east-1.on.aws/docs)

Heart disease risk model on the public UCI Heart Disease data (303 patients, 13 clinical inputs). I compared five model families (Logistic Regression, Random Forest, XGBoost, SVM, a PyTorch network) and serve tuned XGBoost with exact SHAP explanations for every prediction. Nested cross-validated AUC 0.88 (0.87 to 0.89 over five training seeds), and 0.96 on 61 held-back patients.

Version 2 (November 2026) is an audit of my own first version. I had picked the threshold on the test set and reported recall 0.93 on the same patients; on patients the model never saw, that cut gives 0.83. I moved SMOTE inside the cross-validation folds, chose the threshold on out-of-fold scores from a stated cost (one missed patient counts as 3 false alarms: recall 0.92, precision 0.63), compared raw, Platt and isotonic calibration and kept the raw score, and checked every quoted gain across five seeds.

Served as a FastAPI service on AWS Lambda and Render, with a data dictionary, a request log and a drift check whose PSI limits are measured at the window size: the textbook 0.10 limit alerted in 76% of unchanged windows of 50. A replay caught all 3 shifted patient streams. 29 tests run on every push in GitHub Actions. The monitoring has seen replayed patients only.

On the public NHEFS cohort (1,629 people), quitting smoking raised weight by 3.27 kg among quitters by propensity score matching, beside 3.47 kg by G-computation and 3.34 kg by weighting. I reran the placebo, random-cause and subset checks on the headline estimator itself. Cox PH and a random survival forest agreed at 0.80 concordance for 10-year mortality, and the unadjusted survival gap was explained by age.

Built with: Python, scikit-learn, XGBoost, imbalanced-learn, SHAP, PyTorch, DoWhy, lifelines, scikit-survival, MLflow, FastAPI, Pydantic, Docker, AWS Lambda, ECR, Mangum, Render, GitHub Actions

---

### 📈 [Complaint Volume Forecast](https://github.com/Shrikant-Sharma/complaint-volume-forecast) · [Live page](https://complaint-volume-forecast.streamlit.app)

Weekly time series forecasts of consumer complaint volume for nine product lines, one to eight weeks ahead, from the CFPB's public Consumer Complaint Database (18.5M complaints, 2018 to 2026). Four methods each give a number and a range: a four-week mean, a seasonal baseline, and Poisson and negative binomial regressions. A back-test stands at 156 past weeks and keeps 27,504 forecasts, each made only from earlier weeks.

The simple method won, and that is the finding. In my run of November 27, 2026, six weeks ahead, the negative binomial model's error was 9.2% of volume against 10.1% for the four-week mean, but the interval on that gap from resampled blocks of weeks runs from -2.3 to +1.0 points, and the baseline was better on 6 of 9 lines. Every range was counted, not assumed: Poisson's 80% range held 23% of weeks, the negative binomial's 80%. One spike week (36,320 complaints against a usual 373) sent an unguarded model's next forecast to 3.8 quintillion until I took spikes out of its history.

From forecast to staff. An integer program (SciPy, HiGHS) turns the forecast into whole agents by team, and a replay of 151 real weeks prices each service level: the 80% level cost 12.7% over perfect foresight and fully handled 90% of weeks. I plan to 80%, because each step above it cost $45 and then $82 for every minute it rescued. A weekly job on GitHub Actions runs every Monday: it fetches new counts, logs every forecast and scores it once the real count can be trusted, and it ran once on AWS EC2. Handling times and costs are stated assumptions, not a real operation. The reasoning is in [DECISIONS.md](https://github.com/Shrikant-Sharma/complaint-volume-forecast/blob/main/DECISIONS.md).

Also measured. An add-on forecasts 51 states, from 18 to 14,000 complaints a week. A hierarchical Bayesian count model in PyMC tied a four-week mean on error (10.7% each) and cut its bias from -7.1% to -0.4%, while one LightGBM model across units (mlforecast) was worse on 16 of 17 small units. Each gap was checked over five and three training seeds, and no gain on error survived.

Built with: Python, pandas, statsmodels, SciPy (HiGHS), PyMC, mlforecast, LightGBM, GitHub Actions, AWS EC2, Git

---

### 📊 [Pharma Compliance Spend Analytics](https://github.com/Shrikant-Sharma/pharma-compliance-spend-analytics) · [Live dashboards](https://public.tableau.com/shared/ZSDPNCN8B?:display_count=n&:origin=viz_share_link)

Compliance spend analytics on real CMS Open Payments data: 16M+ federal records ($13B). Sampled 989K transactions across 289K unique HCPs and engineered 5 HCP-level features.

The disagreement was the finding. Within-specialty z-scores plus global IQR, with a $500 monetary floor and concentration logic, flagged the top 1.67% as a HIGH-tier triage queue. Isolation Forest detection was layered on top with contamination deliberately matched to the rules' flag rate so the two were comparable. Reconciliation surfaced three structurally distinct archetypes — captured specialists (both methods agree), captured generalists (rules-only), and industry consultants (ML-only) — that no single method catches alone. The monetary floor alone lifted flag precision from 17.7% to 73.7%, a simple rule outperforming added model complexity.

Engineered for reuse and verified across backends. The same feature pipeline runs identically on Pandas, Snowflake, and PySpark with cross-platform row-level equivalence verified. Snowflake SQL quantified that the top 4 device manufacturers (Arthrex, Stryker, Zimmer Biomet, Smith+Nephew) capture 59.7% of orthopedic surgery payments, visualized in two interactive Tableau Public dashboards.

Built with: Python (Pandas, Scikit-learn, PySpark), Snowflake, Tableau, Git

---

## 🌱 Currently Deepening
Agentic AI production patterns • RAG evaluation • Causal inference at scale • AI-assisted development (Claude Code, Model Context Protocol)


## 📫 Let's Connect
[![Website](https://img.shields.io/badge/Website-0A1628?style=flat&logo=githubpages&logoColor=34D4E4)](https://shrikant-sharma.github.io)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://linkedin.com/in/shrikant-sharma)
[![Email](https://img.shields.io/badge/Email-EA4335?style=flat&logo=gmail&logoColor=white)](mailto:shrikant.sharma@myyahoo.com)
