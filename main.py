import streamlit as st
import pandas as pd
from agent_logic import create_agent, clean_dataframe, get_all_figures
from langchain_core.messages import AIMessage, HumanMessage
import os
from dotenv import load_dotenv

# Load environment variables (API keys)
load_dotenv()

st.set_page_config(page_title="Agentic Data Analyst", page_icon="🕵️‍♀️", layout="wide")

# --- Header with Logo ---
# Logo path
LOGO_PATH = "logo.png"

col1, col2 = st.columns([1, 8])

with col1:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=100)
    else:
        st.write("🕵️‍♀️")

with col2:
    st.title("Agentic Data Analyst (LangChain)")


# Constants
FILE_PATH = 'Analisi_scostamenti-9.xlsx'

# --- Data Loading & Cleaning ---
@st.cache_data
def load_and_clean_data(file_path):
    if not os.path.exists(file_path):
        return None
    try:
        df = pd.read_excel(file_path)
        df = clean_dataframe(df)
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

df_original = load_and_clean_data(FILE_PATH)

if df_original is None:
    st.stop()

# --- Sidebar ---
with st.sidebar:
    st.header("Settings")
    model_choice = st.selectbox("Model", ["gpt-4", "gpt-3.5-turbo", "gemini-1.5-pro", "gemini-1.5-flash", "gpt-oss:20b"], index=0)
    
    st.divider()
    st.header("Date Filter (DT_CHIUSURA)")
    
    # Date Filtering Logic
    # Date Filtering Logic
    if 'DT_CHIUSURA' in df_original.columns:
        min_date = df_original['DT_CHIUSURA'].min()
        max_date = df_original['DT_CHIUSURA'].max()
        
        if pd.notnull(min_date) and pd.notnull(max_date):
            col1_sb, col2_sb = st.columns(2)
            start_date = col1_sb.date_input("Start", min_date, min_value=min_date, max_value=max_date)
            end_date = col2_sb.date_input("End", max_date, min_value=min_date, max_value=max_date)
            
            # --- Persistence Logic with Date Filter ---
            filter_key = f"{start_date}_{end_date}"
            
            if "last_filter_key" not in st.session_state or st.session_state.last_filter_key != filter_key:
                # Filter changed -> Reset to original + mask
                mask = (df_original['DT_CHIUSURA'] >= pd.to_datetime(start_date)) & (df_original['DT_CHIUSURA'] <= pd.to_datetime(end_date))
                st.session_state.current_df = df_original.loc[mask].copy()
                st.session_state.last_filter_key = filter_key
                st.info(f"Filtered Data: {len(st.session_state.current_df)} / {len(df_original)} rows")
            
            df_filtered = st.session_state.current_df
            
        else:
            st.warning("Invalid dates in DT_CHIUSURA.")
            if "current_df" not in st.session_state:
                st.session_state.current_df = df_original.copy()
            df_filtered = st.session_state.current_df
    else:
        # No DT_CHIUSURA
        st.caption("DT_CHIUSURA not found.")
        if "current_df" not in st.session_state:
             st.session_state.current_df = df_original.copy()
        df_filtered = st.session_state.current_df

    st.divider()
    with st.expander("Clustering Parameters (Advanced)"):
         st.caption("Regola la sensibilità dell'algoritmo.")
         min_cluster_size = st.slider("Min Cluster Size", 2, 50, 5, help="Dimensione minima di un cluster.")
         min_samples = st.slider("Min Samples", 1, 20, 3, help="Più è basso, più frammentati sono i cluster.")
         umap_neighbors = st.slider("UMAP Neighbors", 5, 50, 15, help="Bilancia struttura locale (basso) vs globale (alto).")
         cluster_method = st.selectbox("Cluster Selection Method", ["eom", "leaf"], index=0, help="'eom' (Excess of Mass) fa cluster grandi. 'leaf' fa cluster più piccoli e frammentati.")

    st.divider()
    with st.expander("Safety Limits (Stop Thinking)"):
        st.caption("Controlla quanto tempo l'agente può 'pensare' prima di fermarsi.")
        max_iter = st.slider("Max Iterations", 5, 1000, 100, help="Numero massimo di passaggi logici.")
        max_time = st.number_input("Max Time (seconds)", min_value=10, max_value=600, value=120, help="Tempo massimo in secondi prima del time-out.")
        fast_mode = st.checkbox("Fast Clustering (Multi-core)", value=False, help="Usa tutti i core della CPU. Più veloce, ma i risultati possono variare leggermente ogni volta.")
        use_ai_naming = st.checkbox("Enable AI Cluster Naming", value=False, help="Usa l'AI per dare nomi descrittivi ai cluster. Può essere lento (30s+). Se disattivato, usa nomi euristici rapidi.")
        memory_window = st.slider("Memory Window", 1, 20, 10, help="Numero di messaggi recenti da ricordare. Riduci se l'agente rallenta.")

    st.divider()
    if st.button("Clear Memory"):
        st.session_state.messages = []
        st.session_state.agent_memory = []
        st.rerun()

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_memory" not in st.session_state:
    st.session_state.agent_memory = []

# --- Initialize Agent ---
executor = create_agent(
    dataframe=df_filtered, 
    model_name=model_choice, 
    max_iterations=max_iter, 
    max_execution_time=max_time,
    fast_mode=fast_mode,
    use_ai_naming=use_ai_naming,
    min_cluster_size=min_cluster_size,
    min_samples=min_samples,
    umap_neighbors=umap_neighbors,
    cluster_selection_method=cluster_method
)

# --- Chat Interface ---

# Display History
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Check for stored figures
        if "figures" in msg and msg["figures"]:
            for j, fig in enumerate(msg["figures"]):
                # Check type of figure to render correctly
                if hasattr(fig, "canvas"): # Matplotlib
                    st.pyplot(fig)
                elif hasattr(fig, "show"): # Plotly
                    st.plotly_chart(fig, use_container_width=True, key=f"hist_chart_{i}_{j}")

# User Input
if prompt := st.chat_input("Ask me about your data (PCA, Anomalies, etc.)..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Process with Agent
    with st.chat_message("assistant"):
        with st.status("Thinking...", expanded=True) as status:
            try:
                # Prepare Inputs (Windowed Memory)
                # Slice the memory to keep only the last N messages
                windowed_history = st.session_state.agent_memory[-memory_window:] if memory_window > 0 else []
                
                inputs = {
                    "input": prompt,
                    "chat_history": windowed_history
                }
                
                # Execute
                result = executor.invoke(inputs)
                output_text = result["output"]
                
                # Capture Figures
                # Use centralized retrieval from agent_logic
                captured_figures = get_all_figures(executor)

                # Render figures
                for k, fig in enumerate(captured_figures):
                    # Check for Matplotlib first (since they also have a .show() method)
                    if hasattr(fig, "canvas"): 
                         st.pyplot(fig)
                    elif hasattr(fig, "show"): 
                        st.plotly_chart(fig, use_container_width=True, key=f"new_chart_{len(st.session_state.messages)}_{k}")


                # Update Memory with Text
                st.session_state.agent_memory.append(HumanMessage(content=prompt))
                st.session_state.agent_memory.append(AIMessage(content=output_text))
                
                status.update(label="Analysis Complete", state="complete", expanded=False)
                st.markdown(output_text)

                # Store message with figures
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": output_text,
                    "figures": captured_figures
                })

            except Exception as e:
                status.update(label="Error", state="error")
                st.error(f"An error occurred: {e}")
