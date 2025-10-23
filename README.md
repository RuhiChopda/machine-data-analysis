# Industrial Data Science Platform

A comprehensive two-part data science solution for cyclone machine sensor analysis and RAG-based technical document querying.

## 🎯 Project Overview

This platform delivers a complete industrial data science solution comprising:

1. **Task 1: Cyclone Machine Sensor Analysis** - Advanced time series analysis with anomaly detection and forecasting
2. **Task 2: RAG + LLM System** - Intelligent document querying system for technical documentation

## ✨ Key Features

### Task 1 - Machine Data Analysis
- **Data Processing**: Handle 370,000+ sensor records with automatic quality checks
- **Shutdown Detection**: Automated identification of maintenance windows and unplanned outages
- **Operational State Clustering**: ML-based segmentation of operating conditions
- **Anomaly Detection**: Context-aware anomaly identification with root cause analysis
- **Forecasting**: 1-hour ahead temperature prediction using ARIMA, LSTM, and Prophet
- **Interactive Dashboard**: Real-time visualization and downloadable insights

### Task 2 - RAG Document System
- **Document Processing**: Support for PDF and text documents with metadata extraction
- **Semantic Search**: Vector embeddings using sentence-transformers
- **Hybrid Retrieval**: Combined semantic and keyword-based search
- **LLM Integration**: Answer generation using Flan-T5 with source citations
- **Guardrails**: Confidence scoring, fallback responses, and quality monitoring

## 🚀 Quick Start

### Prerequisites

Install the required Python packages:

```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn plotly
pip install sentence-transformers transformers torch
pip install faiss-cpu python-pptx statsmodels
pip install hdbscan prophet tensorflow
