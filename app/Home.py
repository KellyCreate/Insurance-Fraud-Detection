import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="FraudShield AI 🚗🛡️",
    page_icon="🚗",
    layout="wide"
)

# ---------------------------
# APP HEADER
# ---------------------------
st.title("FraudShield AI 🚗🛡️")
st.subheader("An ML-powered Auto Insurance Fraud Detection System")
st.markdown("---")


st.header("Welcome to FraudShield AI")
st.write("""
This project explores how **machine learning** can improve 
fraud detection and risk management in the **auto insurance industry**.

**Current Progress:**  
✅ Phase 1: Fraud detection with supervised ML  
🚧 Phase 2: Anomaly detection (unsupervised ML)  
🚧 Phase 3: Explainability (SHAP/LIME)  
🚧 Phase 4: Underwriting assistant (hybrid rules + ML)  

**Navigate through the project deliverables.**
""")


st.header("Roadmap: Upcoming Phases")
st.write("""
🚧 **Phase 2: Anomaly Detection**  
- Isolation Forest, Autoencoders, DBSCAN  
- Detect hidden fraud patterns without labels  

🚧 **Phase 3: Explainability**  
- SHAP & LIME to explain why a claim is flagged   
- Build user trust & compliance-friendly outputs  

🚧 **Phase 4: Smart Underwriting Assistant**  
- Hybrid rules + ML to recommend premiums  
- Risk tiers & claim history profiling  

🚧 **Phase 5: Interactive Dashboards**  
- Visual fraud trends, claim segmentation  
- Executive insights for underwriters
""")
st.info("Stay tuned! These features will be integrated as the project evolves.")
