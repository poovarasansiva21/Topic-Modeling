from pathlib import Path
from typing import List


def build_bibtex() -> str:
    references = [
        "@article{topicmodeling2024, author={Anonymous Authors}, title={Topic Modeling for Educational Discussion Analysis}, journal={Journal Placeholder}, year={2024}}",
        "@inproceedings{lda2003, author={Blei and Lafferty}, title={Latent Dirichlet Allocation}, booktitle={Proceedings of the International Conference on Machine Learning}, year={2003}}",
        "@article{sentiment2017, author={Pang and Lee}, title={Opinion Mining and Sentiment Analysis}, journal={Foundations and Trends in Information Retrieval}, year={2017}}",
        "@article{bertopic2022, author={Grootendorst}, title={BERTopic: Neural topic modeling with a class-based TF-IDF procedure}, journal={arXiv preprint arXiv:2203.05794}, year={2022}}",
    ]
    return "\n\n".join(references)
