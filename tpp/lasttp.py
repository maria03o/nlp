import os
import csv
import streamlit as st
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
import time

# Page configuration
st.set_page_config(
    page_title="Text Classification System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #2563eb 0%, #3b82f6 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
    .stat-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .stat-value {
        font-size: 2.5rem;
        font-weight: bold;
        margin: 0;
    }
    .stat-label {
        font-size: 0.9rem;
        color: #64748b;
        margin-top: 0.5rem;
    }
    .info-box {
        background: #dbeafe;
        border-left: 4px solid #2563eb;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .success-box {
        background: #d1fae5;
        border-left: 4px solid #10b981;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .warning-box {
        background: #fef3c7;
        border-left: 4px solid #f59e0b;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'results' not in st.session_state:
    st.session_state.results = None
if 'processed' not in st.session_state:
    st.session_state.processed = False

# Download NLTK data
@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    return set(stopwords.words('english'))

stop_words = download_nltk_data()

# Initialize tokenizer
tokenizer = RegexpTokenizer(
    r'(?:[A-Za-z]\.)+|[A-Za-z]+[\-@]\d+(?:\.\d+)?|\d+[A-Za-z]+|\d+(?:[.,\-]\d+)?%?|\w+(?:[-/]\w+)*|[.!?]+'
)

# Helper functions
def read_file_safely(path):
    """Try reading a file using common encodings."""
    encodings = ["utf-8", "latin-1", "iso-8859-1", "windows-1252"]
    for enc in encodings:
        try:
            with open(path, "r", encoding=enc, errors="ignore") as f:
                return f.read()
        except Exception:
            continue
    raise ValueError(f"Cannot decode file: {path}")

def get_sliding_windows(tokens, window_size):
    """Generate sliding windows from tokens."""
    if window_size > len(tokens):
        return []
    return [tokens[i:i+window_size] for i in range(len(tokens) - window_size + 1)]

def preprocess_text(text, remove_stopwords=True, lowercase=True):
    """Preprocess text based on settings."""
    if lowercase:
        text = text.lower()
    
    tokens = tokenizer.tokenize(text)
    
    if remove_stopwords:
        tokens = [t for t in tokens if t not in stop_words]
    
    tokens = [t for t in tokens if t not in ("<s>", "</s>")]
    return tokens

def process_classification(articles_dir, attributes_dir, remove_stopwords, lowercase, max_window_size):
    """Main processing function."""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Load attributes
        status_text.text("📂 Loading attribute files...")
        attributes_keywords = {}
        
        attr_files = sorted(os.listdir(attributes_dir))
        for idx, attr_file in enumerate(attr_files):
            path = os.path.join(attributes_dir, attr_file)
            content = read_file_safely(path)
            
            keyword_phrases = set()
            for line in content.splitlines():
                kw = line.strip()
                if lowercase:
                    kw = kw.lower()
                if not kw:
                    continue
                
                tokens = preprocess_text(kw, remove_stopwords, lowercase)
                if len(tokens) > 0:
                    keyword_phrases.add(tuple(tokens))
            
            attributes_keywords[attr_file] = [list(t) for t in keyword_phrases]
            progress_bar.progress((idx + 1) / (len(attr_files) + len(os.listdir(articles_dir))))
        
        status_text.text(f"✓ Loaded {len(attributes_keywords)} attribute files")
        time.sleep(0.5)
        
        # Process articles
        results = []
        articles = sorted(os.listdir(articles_dir))
        total_items = len(attr_files) + len(articles)
        
        for idx, article_file in enumerate(articles):
            status_text.text(f"📄 Processing article {idx + 1}/{len(articles)}: {article_file}")
            
            article_path = os.path.join(articles_dir, article_file)
            text = read_file_safely(article_path)
            tokens = preprocess_text(text, remove_stopwords, lowercase)
            
            # Precompute sliding windows
            max_kw_len = max(len(kw) for kws in attributes_keywords.values() for kw in kws)
            windows_by_size = {
                w: get_sliding_windows(tokens, w) 
                for w in range(1, min(max_kw_len + 1, max_window_size + 1))
            }
            
            row = {"Article": article_file}
            
            # Count attributes
            for attr_name, kw_list in attributes_keywords.items():
                count = 0
                for kw in kw_list:
                    kw_len = len(kw)
                    if kw_len == 1:
                        count += tokens.count(kw[0])
                    else:
                        for window in windows_by_size.get(kw_len, []):
                            if window == kw:
                                count += len(kw)
                row[attr_name] = count
            
            results.append(row)
            progress_bar.progress((len(attr_files) + idx + 1) / total_items)
        
        progress_bar.progress(100)
        status_text.text(f"✅ Processing complete! Processed {len(results)} articles")
        
        return pd.DataFrame(results)
    
    except Exception as e:
        st.error(f"❌ Error occurred: {str(e)}")
        return None

# Header
st.markdown("""
<div class="main-header">
    <h1>📚 Text Classification System</h1>
    <p style="font-size: 1.1rem; margin: 0.5rem 0 0 0;">Logistic Regression with Attribute-based Features</p>
    <p style="font-size: 0.9rem; opacity: 0.9; margin: 0.3rem 0 0 0;">Master 2 SII - TALN | TP N°5 - Part 3</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    st.subheader("📂 Data Sources")
    articles_dir = st.text_input(
        "Articles Directory",
        value="TP/All-in-many",
        help="Folder containing 117 training articles"
    )
    
    attributes_dir = st.text_input(
        "Attributes Directory",
        value="Attributes",
        help="Folder containing 18 attribute files"
    )
    
    st.divider()
    
    st.subheader("🔧 Preprocessing Settings")
    max_window_size = st.slider(
        "Max Window Size",
        min_value=1,
        max_value=10,
        value=5,
        help="Maximum n-gram size for sliding window"
    )
    
    remove_stopwords = st.checkbox(
        "Remove Stopwords",
        value=True,
        help="Filter out common English stopwords"
    )
    
    lowercase = st.checkbox(
        "Convert to Lowercase",
        value=True,
        help="Normalize text to lowercase"
    )
    
    st.divider()
    
    st.subheader("💾 Output")
    output_filename = st.text_input(
        "Output Filename",
        value="classification_results.csv"
    )

# Main content
tab1, tab2, tab3 = st.tabs(["📊 Process Data", "📈 Results", "ℹ️ Information"])

with tab1:
    st.header("Process Classification Data")
    
    # Info boxes
    st.markdown("""
    <div class="info-box">
        <strong>ℹ️ Processing Steps:</strong>
        <ul style="margin: 0.5rem 0 0 0;">
            <li>Text preprocessing (tokenization, lowercase, stopword removal)</li>
            <li>Sliding window generation for n-gram matching</li>
            <li>Attribute counting based on keyword sequences</li>
            <li>Feature vector generation (18 attributes per article)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Validation
    col1, col2 = st.columns(2)
    
    with col1:
        if os.path.exists(articles_dir):
            article_count = len(os.listdir(articles_dir))
            st.success(f"✓ Articles directory found: {article_count} files")
        else:
            st.error("❌ Articles directory not found")
    
    with col2:
        if os.path.exists(attributes_dir):
            attr_count = len(os.listdir(attributes_dir))
            st.success(f"✓ Attributes directory found: {attr_count} files")
        else:
            st.error("❌ Attributes directory not found")
    
    st.divider()
    
    # Process button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 Process Data", type="primary", use_container_width=True):
            if not os.path.exists(articles_dir):
                st.error("Please provide a valid articles directory")
            elif not os.path.exists(attributes_dir):
                st.error("Please provide a valid attributes directory")
            else:
                with st.spinner("Processing..."):
                    results_df = process_classification(
                        articles_dir,
                        attributes_dir,
                        remove_stopwords,
                        lowercase,
                        max_window_size
                    )
                    
                    if results_df is not None:
                        st.session_state.results = results_df
                        st.session_state.processed = True
                        
                        # Save to CSV
                        results_df.to_csv(output_filename, index=False)
                        
                        st.balloons()
                        st.success(f"✅ Processing complete! Results saved to: {output_filename}")

with tab2:
    st.header("Classification Results")
    
    if st.session_state.results is not None:
        df = st.session_state.results
        
        # Statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="stat-card" style="background: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%); color: white;">
                <div class="stat-value">{len(df)}</div>
                <div class="stat-label" style="color: rgba(255,255,255,0.9);">Total Articles</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="stat-card" style="background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white;">
                <div class="stat-value">{len(df.columns) - 1}</div>
                <div class="stat-label" style="color: rgba(255,255,255,0.9);">Attributes</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="stat-card" style="background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%); color: white;">
                <div class="stat-value">4</div>
                <div class="stat-label" style="color: rgba(255,255,255,0.9);">Classes</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="stat-card" style="background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); color: white;">
                <div class="stat-value">✓</div>
                <div class="stat-label" style="color: rgba(255,255,255,0.9);">Complete</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.divider()
        
        # Export button
        col1, col2, col3 = st.columns([3, 1, 1])
        with col2:
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name=output_filename,
                mime="text/csv",
                use_container_width=True
            )
        
        with col3:
            if st.button("📊 Show Stats", use_container_width=True):
                st.session_state.show_stats = True
        
        # Show statistics
        if hasattr(st.session_state, 'show_stats') and st.session_state.show_stats:
            st.subheader("📊 Attribute Statistics")
            
            # Calculate stats for numeric columns
            numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
            stats_df = df[numeric_cols].describe().T
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Mean Token Count", f"{stats_df['mean'].mean():.2f}")
                st.metric("Max Token Count", f"{stats_df['max'].max():.0f}")
            
            with col2:
                st.metric("Min Token Count", f"{stats_df['min'].min():.0f}")
                st.metric("Std Deviation", f"{stats_df['std'].mean():.2f}")
        
        st.divider()
        
        # Display results table
        st.subheader("📋 Results Table")
        
        # Search functionality
        search = st.text_input("🔍 Search articles", "")
        
        if search:
            filtered_df = df[df['Article'].str.contains(search, case=False)]
        else:
            filtered_df = df
        
        st.dataframe(
            filtered_df,
            use_container_width=True,
            height=400
        )
        
        st.info(f"Showing {len(filtered_df)} of {len(df)} articles")
        
    else:
        st.info("👈 Process data first to see results")
        st.markdown("""
        <div class="warning-box">
            <strong>⚠️ No Results Yet</strong>
            <p>Please go to the "Process Data" tab and click the "Process Data" button to generate results.</p>
        </div>
        """, unsafe_allow_html=True)

with tab3:
    st.header("ℹ️ Information")
    
    st.markdown("""
    <div class="info-box">
        <h3>📚 About This System</h3>
        <p>This text classification system uses Logistic Regression with attribute-based features to classify 
        research articles from the Evolutionary Intelligence Journal.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.subheader("📊 Dataset Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Training Data:**
        - 117 articles (titles and abstracts)
        - Volume 18 of Evolutionary Intelligence Journal
        - Located in `All-in-many/` folder
        """)
    
    with col2:
        st.markdown("""
        **Attributes:**
        - 18 attribute files
        - Each contains related word sequences
        - Located in `Attributes/` folder
        """)
    
    st.divider()
    
    st.subheader("🏷️ Classification Classes")
    
    st.markdown("""
    <div class="warning-box">
        <strong>Class 1:</strong> Metaheuristics<br>
        <strong>Class 2:</strong> Machine & Deep Learning<br>
        <strong>Class 3:</strong> Combination of Metaheuristics & ML/DL<br>
        <strong>Class 4:</strong> Others
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    st.subheader("🔧 Feature Extraction")
    
    st.markdown("""
    Each article is represented as an instance with 18 attributes (features):
    
    1. **Tokenization**: Text is split into tokens using regex patterns
    2. **Normalization**: Optional lowercase conversion and stopword removal
    3. **Sliding Windows**: N-gram windows generated for multi-token matching
    4. **Counting**: Number of occurrences of each attribute's keywords
    5. **Feature Vector**: 18-dimensional vector representing the article
    """)
    
    st.divider()
    
    st.subheader("💡 Usage Tips")
    
    st.markdown("""
    - **Adjust preprocessing settings** in the sidebar for different results
    - **Max window size** controls the longest n-gram to match
    - **Remove stopwords** can improve or reduce accuracy depending on keywords
    - **Download results** as CSV for further analysis in other tools
    """)

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #64748b; padding: 1rem;">
    <p>Université des Sciences et de la Technologie Houari Boumediene<br>
    Faculté d'Informatique - Département d'Intelligence Artificielle et Sciences des Données<br>
    Master 2 SII - Module TALN - TP N°5</p>
</div>
""", unsafe_allow_html=True)