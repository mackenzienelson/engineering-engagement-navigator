"""Penn State Engineering Engagement Navigator.

A retrieval-augmented assistant that answers questions from outside organizations
using only official Penn State College of Engineering pages, with a citation on
every sentence.

Pipeline:  scraper -> clean -> chunk -> vector_search (index) -> hybrid_search -> answer -> server
"""
