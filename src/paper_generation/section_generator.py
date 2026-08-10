from pathlib import Path
from typing import List, Dict

from src.config import PROJECT_ROOT


def build_sections() -> Dict[str, str]:
    title = "A Multi-Source Temporal and Sentiment-Aware LDA Framework with Topic Stability Analysis for Online Education"
    abstract = (
        "This paper presents a multi-source topic modeling framework for online education discussion data that integrates temporal analysis, sentiment analysis, semantic topic labeling, and topic stability evaluation. The framework leverages existing LDA-based analyses and project outputs to investigate how latent topics emerge from online educational discussions, how they evolve over time, and how they vary by sentiment and source. The study uses previously generated topic coherence, diversity, stability, and sentiment metrics to support a structured evaluation of the proposed pipeline. The resulting workflow is designed to support reproducible analysis of educational discourse and to provide publication-ready assets for downstream reporting. The work emphasizes interpretability, robustness, and reuse of existing project outputs rather than retraining or introducing new synthetic results."
    )
    keywords = ["topic modeling", "online education", "sentiment analysis", "temporal analysis", "LDA", "topic stability"]
    intro = (
        "Online education generates large volumes of discussion data across multiple sources, including course reviews, forums, and social platforms. Understanding the latent themes in these discussions is important for educators, researchers, and platform designers. This project extends prior topic modeling work by integrating multiple analytical layers into a unified research workflow."
    )
    literature_review = (
        "Prior work on topic modeling in education has focused on extracting themes from learner-generated content, often using LDA or related approaches. The present project builds on those ideas by combining temporal analysis, sentiment analysis, semantic labeling, and stability assessment in a single framework."
    )
    research_gap = (
        "Existing educational topic modeling studies often analyze a single source or a single evaluation dimension. The present framework addresses this gap by combining multi-source analysis, temporal evolution, sentiment variation, semantic interpretation, and stability assessment within one reproducible pipeline."
    )
    proposed_framework = (
        "The proposed framework integrates preprocessing, topic modeling, semantic labeling, temporal analysis, sentiment analysis, stability analysis, and visualization. It reuses the completed project outputs and supports reproducible generation of research figures, tables, and manuscript assets."
    )
    methodology = (
        "The methodology uses the existing processed dataset and previously generated outputs from the completed project phases. Topic modeling is based on the production LDA model, while semantic labels, temporal trends, sentiment summaries, and stability metrics are reused from the existing results tables and reports."
    )
    experimental_setup = (
        "The experimental setup relies on the existing results stored under the results directory. These include topic coherence, diversity, topic stability, sentiment summaries, and model comparison artifacts generated in earlier phases of the project."
    )
    results = (
        "The project outputs include topic coherence and diversity summaries, topic stability metrics, temporal topic trends, and sentiment summaries. These outputs are used to support the paper narrative without fabricating additional results."
    )
    discussion = (
        "The integrated framework provides a practical and interpretable approach for studying educational discussions. The combination of semantic labeling and stability analysis makes the discovered topics easier to interpret and more robust to stochastic variation."
    )
    threats = (
        "Potential threats to validity include the synthetic nature of the current dataset, the limited number of documents, and the dependence on existing preprocessing choices. These factors constrain the generalizability of the findings."
    )
    limitations = (
        "The analysis is limited by the available dataset size and by the fact that the paper is built from existing project outputs rather than a new experimental campaign."
    )
    future_work = (
        "Future work may extend the framework to larger, real-world educational datasets, incorporate additional models, and evaluate the approach across more domains and time periods."
    )
    conclusion = (
        "This project demonstrates a reproducible and publication-oriented workflow for topic modeling in online education. By combining temporal, sentiment, semantic, and stability analyses, it provides a richer basis for interpreting educational discussion topics."
    )
    acknowledgements = "The authors would like to acknowledge the existing project outputs and the completed phases that made this manuscript generation workflow possible."

    return {
        "title": title,
        "abstract": abstract,
        "keywords": ", ".join(keywords),
        "introduction": intro,
        "literature_review": literature_review,
        "research_gap": research_gap,
        "proposed_framework": proposed_framework,
        "methodology": methodology,
        "experimental_setup": experimental_setup,
        "results": results,
        "discussion": discussion,
        "threats_to_validity": threats,
        "limitations": limitations,
        "future_work": future_work,
        "conclusion": conclusion,
        "acknowledgements": acknowledgements,
    }
