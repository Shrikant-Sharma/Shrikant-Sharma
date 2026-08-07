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

## 🚀 Featured Projects

### 🧬 [Clinical Trial Intelligence System](https://github.com/Shrikant-Sharma/clinical-trial-rag) · [Live demo](https://shrikant-clinical-rag.streamlit.app)

Agentic RAG pipeline over 484 ClinicalTrials.gov oncology and cardio-metabolic protocols (3,264 chunks). Phase 2 upgraded the baseline to a LangGraph-orchestrated Corrective RAG (CRAG) pattern with LLM-as-judge document relevance grading, query rewriting on poor retrieval, and bounded retries. Three independent refusal gates were empirically validated when gibberish input scored 0.91 cosine similarity but was correctly refused by the grader. Phase 3 added a cross-encoder reranker (MS-MARCO MiniLM-L-6-v2) for two-stage retrieval before deduplication, fixing a documented bi-encoder failure where generic trastuzumab studies ranked above actually-relevant trastuzumab-deruxtecan (T-DXd) chunks on HER2-positive antibody-drug conjugate queries. PubMedBERT embeddings, FAISS retrieval, Groq Llama 3.3 70B with source-cited responses. Two-mode UI lets users A/B the agentic flow against the baseline pipeline. Live demo includes graceful rate-limit handling. Evaluated retrieval and generation with RAGAS-equivalent metrics across a 25-query stress test and 3 chunking strategies.

**Built with:** Python, LangGraph, Sentence Transformers, PubMedBERT, MS-MARCO Cross-Encoder, Groq Llama 3.3 70B, FAISS, RAGAS, Streamlit, Git

---

### 🩺 [Patient Risk Stratification Pipeline](https://github.com/Shrikant-Sharma/patient-risk-stratification) · [Live API](https://fcwkvdgi7lo2hp2xtfmyxzieia0xmfwr.lambda-url.us-east-1.on.aws/docs)

End-to-end ML pipeline on the UCI Heart Disease dataset (303 patients, 13 clinical features). Trained 5 classification models (Logistic Regression, Random Forest, XGBoost, SVM, PyTorch NN) with MLflow experiment tracking; tuned top 3 via RandomizedSearchCV with 5-fold cross-validation. Tuned XGBoost reached 0.95 AUC-ROC with 0.93 recall at clinical operating threshold. Added SHAP TreeExplainer for global and per-patient explanations, calibration analysis (Brier score 0.092, reliability curves), and threshold tuning for clinical screening. Phase 2 added causal inference and survival analysis on the NHEFS cohort (Hernán-Robins canon, 1,629 subjects): estimated the ATT of smoking cessation on weight via propensity score matching + G-computation with three-way convergence within 0.2 kg of the IPW reference; Cox PH and Random Survival Forest agreed at 0.80 test concordance for 10-year mortality, both showing the significant unadjusted Kaplan-Meier difference was pure age confounding. Deployed as a REST API via FastAPI on AWS Lambda (containerized through ECR, served by Mangum).

**Built with:** Python, Scikit-learn, XGBoost, PyTorch, SHAP, DoWhy, lifelines, scikit-survival, MLflow, FastAPI, Pydantic, Docker, AWS Lambda, ECR, Mangum, Git

---

### 📊 [Pharma Compliance Spend Analytics](https://github.com/Shrikant-Sharma/pharma-compliance-spend-analytics) · [Live dashboards](https://public.tableau.com/shared/ZSDPNCN8B?:display_count=n&:origin=viz_share_link)

Compliance spend analytics on real CMS Open Payments data: 16M+ federal records ($13B). Sampled 989K transactions across 289K unique HCPs and engineered 5 HCP-level features. Applied within-specialty z-scores + global IQR with a $500 monetary floor and concentration logic, flagging the top 1.67% as a HIGH-tier triage queue. Layered Isolation Forest ML detection on top; reconciliation against rule-based flags surfaced three structurally distinct compliance archetypes — captured specialists (both methods agree), captured generalists (rules-only), and industry consultants (ML-only) — that no single method catches alone. Snowflake SQL quantified that top 4 device manufacturers (Arthrex, Stryker, Zimmer Biomet, Smith+Nephew) capture 59.7% of orthopedic surgery payments. Same feature pipeline implemented across three execution backends (Pandas, Snowflake, PySpark) with cross-platform row-level equivalence verified. Two interactive Tableau Public dashboards.

**Built with:** Python (Pandas, Scikit-learn, PySpark), Snowflake, Tableau, Git

---

## 🌱 Currently Deepening
Agentic AI production patterns • RAG evaluation • Causal inference at scale


## 📫 Let's Connect
[![Website](https://img.shields.io/badge/Website-0A1628?style=flat&logo=githubpages&logoColor=34D4E4)](https://shrikant-sharma.github.io)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://linkedin.com/in/shrikant-sharma)
[![Email](https://img.shields.io/badge/Email-EA4335?style=flat&logo=gmail&logoColor=white)](mailto:shrikant.sharma@myyahoo.com)
