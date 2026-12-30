# Shrikant Sharma

**Data Scientist | Applied Scientist | ML & AI Engineer | Generative AI, LLM Agents, RAG, NLP | Python, SQL, AWS**

I am a data scientist with approximately 8 years of experience turning operational data into models and tools people act on: review queues, forecasts, LLM assistants and agents, built in Python and SQL.

At Amgen, I cut CMS Open Payments filing preparation from 2 weeks to 4 days, with record rejections below 0.5% in each of 4 annual filings. Here on GitHub are my public projects, each with its code, its results and a live link.

I test a model against the simple alternative and use the one that wins.

## Projects

### [Clinical Trial Intelligence System](https://github.com/Shrikant-Sharma/clinical-trial-rag) · [Live app](https://shrikant-clinical-rag.streamlit.app/)

A LangGraph and Streamlit assistant that answers from 484 trial registry records with citations. Over 5 Amazon Bedrock runs it passed 39–41 of 50 answerable prompts, with no wrong answer and no failed refusal on 20 prompts. A release gate run by GitHub Actions holds it to 169 offline checks, retrieval limits on a 70-question set and a 14-item prompt-injection test: 10 of 14 held, and 4 got through. From the 350 stored answers, a median of 2.6 seconds and about $0.0005 an answer at list price.

`Python` `LangGraph` `Amazon Bedrock` `PubMedBERT` `FAISS` `BM25` `cross-encoder reranking` `MLflow` `GitHub Actions` `Streamlit`

### [Patient Risk Stratification Pipeline](https://github.com/Shrikant-Sharma/patient-risk-stratification) · [Live API](https://fcwkvdgi7lo2hp2xtfmyxzieia0xmfwr.lambda-url.us-east-1.on.aws/docs)

A 13-feature XGBoost heart-disease model, validated with fold-specific oversampling and repeated nested cross-validation: across 5 seeds, AUC ranged from 0.874 to 0.888, versus 0.957 on the 61-patient test split. Deployed as a FastAPI service on AWS Lambda (container image) and Render; both matched 20 reference predictions within 0.0001. In a load test the API held 200 requests a second on a laptop, with a 95th percentile of 20 ms and no errors; on AWS Lambda it passed a 500 ms limit at 2 and 10 requests a second and failed it at 5. 35 offline checks run on every push.

`Python` `scikit-learn` `XGBoost` `TreeSHAP` `causal inference` `propensity-score matching` `MLflow` `FastAPI` `Docker` `Amazon ECR` `AWS Lambda`

### [Payment Transaction Anomaly Detection](https://github.com/Shrikant-Sharma/payment-transaction-anomaly-detection) · [Tableau dashboard](https://public.tableau.com/app/profile/shrikant.sharma/viz/pharma_compliance_dashboard/GeographicSpecialtyOverview)

Screened 288,942 physician payment profiles, built from a random 10% sample of the year's payment rows, with within-specialty z-scores, IQR rules and an Isolation Forest. Both methods flagged 1,600 profiles, and one of them alone flagged 7,398 (Cohen’s kappa 0.289), giving 3 distinct review groups. The same 5 features were rebuilt in PySpark from 988,821 transactions and matched pandas to the cent.

`Python` `pandas` `scikit-learn` `Isolation Forest` `PySpark` `Spark SQL` `Snowflake` `Databricks Jobs` `Delta Lake` `Tableau`

### [Complaint Volume Forecast](https://github.com/Shrikant-Sharma/complaint-volume-forecast) · [Live forecast](https://complaint-volume-forecast.streamlit.app/)

Benchmarked 4 forecasting methods over 156 weekly origins and 27,504 forecasts. A plain 4-week average held its planned demand level more often than a negative binomial model (81.1% against 72.4%), so the simpler method planned the staffing. Weekly forecasting and delayed scoring run on GitHub Actions, with the forecasts, staffing plan and scoreboard published on Streamlit. The first 9 scored 1-week forecasts, from the run due November 30, 2026, had 6.0% weighted error; the scoreboard since then is [results/latest.md](https://github.com/Shrikant-Sharma/complaint-volume-forecast/blob/main/results/latest.md).

`Python` `pandas` `statsmodels` `PyMC` `LightGBM` `MLForecast` `SciPy` `HiGHS` `GitHub Actions` `Streamlit` `Amazon EC2`

### [Care Call Ranking](https://github.com/Shrikant-Sharma/care-call-ranking) · [Live page](https://care-call-ranking.streamlit.app/)

Compared six ways to fill a monthly list of 100 nurse calls on synthetic CMS Medicare claims. On 1,728 held-out synthetic members in 2022, gradient-boosted trees captured 401 of 757 hospital stays against 362 for ranking by prior visits. Four SQL files turn 1,888,860 synthetic claim lines into 677,260 member-month rows and ran unchanged in DuckDB and in a BigQuery sandbox on datasets created with Terraform; row counts and checksums matched for all nine tables. All members are synthetic and the effect of a call is invented in a simulated randomized lottery, so this shows a method and no result for patients.

`Python` `SQL` `DuckDB` `BigQuery (sandbox)` `Terraform` `scikit-learn` `uplift modeling` `Streamlit` `GitHub Actions`

### [Web Attack Triage](https://github.com/Shrikant-Sharma/web-attack-triage) · [Live app](https://web-attack-triage.shrikant-sharma.workers.dev)

A character n-gram logistic regression that scores web requests from 1 (attack) to 99 (clean), trained in scikit-learn and ported to TypeScript in a Cloudflare Worker, which matched Python on 1,000 of 1,000 scores. On ordinary requests from 620 websites held out of training it labeled 0.11% "attack" by mistake. On a real server log from 2026, of 100 distinct requests that Claude judged against one written rule, 39 of the 40 labeled "attack" were attacks, and 12 of 30 drawn from the unflagged rest were attacks it had missed. It reads logs and blocks nothing; the scores are my own model's, not Cloudflare's, and the figures are on held-out websites, not production traffic.

`Python` `scikit-learn` `logistic regression` `TypeScript` `Cloudflare Workers` `Cloudflare Workflows` `Durable Objects` `Workers AI (Llama 3.3 70B)` `GitHub Actions`

## Skills

- **Languages & Libraries:** Python, SQL, R, pandas, NumPy, scikit-learn, XGBoost, LightGBM, PyTorch, statsmodels, SciPy, PyMC, PySpark
- **Machine Learning & Statistics:** logistic regression, random forests, gradient boosting, deep learning (PyTorch, Hugging Face Transformers), classification, feature engineering, anomaly detection, conformal prediction, probability calibration, SHAP, TF-IDF, A/B testing (A/B/n), uplift modeling, causal inference, time-series forecasting, quantile forecasting, mixed-integer linear programming
- **Generative AI & NLP:** Amazon Bedrock, LangGraph, tool calling, MCP, retrieval-augmented generation (RAG), natural language processing (NLP), Hugging Face Transformers, PEFT/LoRA, FAISS, BM25, cross-encoder reranking, rubric-based LLM evaluation
- **Cloud & Data Platforms:** AWS Lambda, Amazon SageMaker, Amazon EC2, Amazon ECR, Databricks, Delta Lake, Spark SQL, Snowflake, DuckDB, data pipelines
- **Tools & Platforms:** Git, CI/CD (GitHub Actions), Docker, MLflow, FastAPI, Streamlit, Tableau, pytest, model deployment

## Connect

Open to Data Scientist, Applied Scientist, Machine Learning Engineer and AI Engineer roles in any industry, and open to relocation.

Email me at [sharma29.shri@gmail.com](mailto:sharma29.shri@gmail.com), or message me on [LinkedIn](https://linkedin.com/in/shrikant-sharma).

[Website](https://shrikant-sharma.github.io) · [Email](mailto:sharma29.shri@gmail.com) · [LinkedIn](https://linkedin.com/in/shrikant-sharma)
