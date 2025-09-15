import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px

# ------------------ Load Data Safely ------------------
@st.cache_data
def load_data():
    products = pd.read_csv("products.csv")
    ratings = pd.read_csv("user_ratings.csv")
    products['product_id'] = products['product_id'].astype(int)
    ratings['product_id'] = ratings['product_id'].astype(int)
    ratings['rating'] = pd.to_numeric(ratings['rating'], errors='coerce')
    ratings = ratings.dropna(subset=['rating'])
    ratings['rating'] = ratings['rating'].astype(float)
    ratings = ratings.sort_values(by=['user_id','product_id']).drop_duplicates(subset=['user_id','product_id'], keep='last')
    products['description'] = products['description'].fillna('')
    return products, ratings

products, ratings = load_data()

# ------------------ TF-IDF Content-Based ------------------
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(products['description'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

def content_recommend(product_name, top_n=5):
    matched = products[products['name'].str.contains(product_name, case=False, regex=False)]
    if matched.empty:
        return pd.DataFrame(columns=['name','category','price','rating','reason'])
    idx = matched.index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    product_indices = [i[0] for i in sim_scores]
    recs = products.iloc[product_indices][['name','category','price','rating']].copy()
    recs['price'] = recs['price'].apply(lambda x: f"${x:.2f}")
    recs['rating'] = recs['rating'].apply(lambda x: f"{x:.1f}")
    recs['reason'] = f"Similar to {product_name}"
    return recs

# ------------------ Collaborative Filtering ------------------
user_item_matrix = ratings.pivot(index='user_id', columns='product_id', values='rating').fillna(0).astype(float)
U, sigma, Vt = np.linalg.svd(user_item_matrix.values, full_matrices=False)
sigma_matrix = np.diag(sigma)
pred_ratings = np.dot(np.dot(U, sigma_matrix), Vt)
pred_df = pd.DataFrame(pred_ratings, index=user_item_matrix.index, columns=user_item_matrix.columns)

def collaborative_recommend(user_id, top_n=5):
    if user_id not in pred_df.index:
        return pd.DataFrame(columns=['name','category','price','rating','reason'])
    user_preds = pred_df.loc[user_id]
    already_rated = ratings[ratings['user_id']==user_id]['product_id'].tolist()
    user_preds = user_preds.drop(index=already_rated, errors='ignore')
    top_products = user_preds.sort_values(ascending=False).head(top_n).index.tolist()
    recs = products[products['product_id'].isin(top_products)][['name','category','price','rating']].copy()
    recs['price'] = recs['price'].apply(lambda x: f"${x:.2f}")
    recs['rating'] = recs['rating'].apply(lambda x: f"{x:.1f}")
    recs['reason'] = "Because you liked similar products"
    return recs

# ------------------ Persona-Based ------------------
def assign_persona(user_id):
    user_products = ratings[ratings['user_id']==user_id].merge(products[['product_id','category']], on='product_id', how='left')
    category_counts = user_products['category'].value_counts()
    persona = category_counts.idxmax() if not category_counts.empty else "General Shopper"
    persona_dict = {
        'Electronics': "Tech Enthusiast",
        'Fitness': "Fitness Freak",
        'Sports': "Fitness Freak",
        'Home Appliances': "Home Helper",
        'Home Decor': "Home Decor Lover",
        'Accessories': "Fashionista",
        'Furniture': "Home Designer"
    }
    return persona_dict.get(persona, "Shopper")

def persona_recommend(user_id, top_n=5):
    persona = assign_persona(user_id)
    if persona=="Tech Enthusiast":
        recs = products[products['category'].isin(['Electronics'])].sort_values('rating',ascending=False).head(top_n)
    elif persona=="Fitness Freak":
        recs = products[products['category'].isin(['Fitness','Sports'])].sort_values('rating',ascending=False).head(top_n)
    elif persona=="Home Decor Lover":
        recs = products[products['category'].isin(['Home Decor','Furniture','Home Appliances'])].sort_values('rating',ascending=False).head(top_n)
    elif persona=="Fashionista":
        recs = products[products['category'].isin(['Accessories'])].sort_values('rating',ascending=False).head(top_n)
    else:
        recs = products.sort_values('rating',ascending=False).head(top_n)
    recs = recs[['name','category','price','rating']].copy()
    recs['price'] = recs['price'].apply(lambda x: f"${x:.2f}")
    recs['rating'] = recs['rating'].apply(lambda x: f"{x:.1f}")
    recs['reason'] = f"Recommended based on your persona: {persona}"
    return recs

# ------------------ Hybrid Recommendation ------------------
def hybrid_recommend(user_id, selected_product=None, top_n=5, alpha=0.5):
    if selected_product:
        content_df = content_recommend(selected_product, top_n=10)
        content_df['rating_float'] = content_df['rating'].astype(float)
    else:
        content_df = products[['name','category','price','rating']].copy()
        content_df['rating_float'] = content_df['rating'].astype(float)
        content_df['reason'] = ""
    collab_df = collaborative_recommend(user_id, top_n=10)
    collab_df['rating_float'] = collab_df['rating'].astype(float)
    merged = pd.concat([content_df, collab_df]).drop_duplicates(subset='name')
    merged['score'] = alpha*merged['rating_float'] + (1-alpha)*merged['rating_float']
    merged = merged.sort_values(by='score', ascending=False).head(top_n)
    merged['price'] = merged['price'].apply(lambda x: f"${float(str(x).replace('$','')):.2f}")
    merged['rating'] = merged['rating_float'].apply(lambda x: f"{x:.1f}")
    merged['reason'] = merged['reason'].fillna("")
    return merged[['name','category','price','rating','reason']]

# ------------------ Semantic Search (Pro) ------------------
def search_product_pro(query, top_n=5):
    query_lower = query.lower()
    query_vec = tfidf.transform([query])
    sim_scores = cosine_similarity(query_vec, tfidf_matrix)
    sim_scores = list(enumerate(sim_scores[0]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[:top_n]
    product_indices = [i[0] for i in sim_scores]
    result = products.iloc[product_indices][['name','category','price','rating','description']].copy()
    result['price'] = result['price'].apply(lambda x: f"${x:.2f}")
    result['rating'] = result['rating'].astype(float).apply(lambda x: f"{x:.1f}")
    result['reason'] = "Matches your search query"
    category_colors = {
        "Electronics":"🔵","Fitness":"🟢","Home Appliances":"🟠",
        "Home Decor":"🟣","Accessories":"🟡","Sports":"🟤","Fashion":"🟥"
    }
    result['category'] = result['category'].apply(lambda x: f"{category_colors.get(x,'⬜')} {x}")
    # Highlight query in name and description
    result['name'] = result['name'].apply(lambda x: x.replace(query, f"**{query}**") if query_lower in x.lower() else x)
    result['description'] = result['description'].apply(lambda x: x.replace(query, f"**{query}**") if query_lower in x.lower() else x)
    return result[['name','category','price','rating','reason','description']]

# ------------------ Display Table ------------------
def display_table(df):
    st.dataframe(df.reset_index(drop=True))

# ------------------ Streamlit UI ------------------
st.set_page_config(page_title="Modern AI E-commerce Recommender", layout="wide")
st.title("🛒 Modern AI E-commerce Recommender")
st.markdown("AI-powered personalized shopping experience. Lightweight, clean, professional!")

menu = ["Home","Content-Based","Collaborative","Hybrid","Search","Trending","Top Products","Persona"]
choice = st.sidebar.selectbox("Navigation", menu)

if choice=="Home":
    st.subheader("Welcome!")
    st.write("Use the sidebar to explore AI-powered recommendations tailored for you.")

elif choice=="Content-Based":
    product_list = products['name'].values
    selected_product = st.selectbox("Select a Product", product_list)
    top_n = st.slider("Number of Recommendations",1,10,5)
    if st.button("Show Recommendations", key="content"):
        result = content_recommend(selected_product, top_n)
        display_table(result)

elif choice=="Collaborative":
    user_list = ratings['user_id'].unique()
    selected_user = st.selectbox("Select User ID", user_list)
    top_n = st.slider("Number of Recommendations",1,10,5)
    if st.button("Show Recommendations", key="collab"):
        result = collaborative_recommend(selected_user, top_n)
        display_table(result)

elif choice=="Hybrid":
    user_list = ratings['user_id'].unique()
    selected_user = st.selectbox("Select User ID", user_list)
    product_list = np.append(["None"], products['name'].values)
    selected_product = st.selectbox("Optional Product", product_list)
    top_n = st.slider("Number of Recommendations",1,10,5)
    alpha = st.slider("Content vs Collaborative Weight",0.0,1.0,0.5,0.1)
    if st.button("Show Recommendations", key="hybrid"):
        if selected_product=="None":
            selected_product=None
        result = hybrid_recommend(selected_user, selected_product, top_n, alpha)
        display_table(result)

elif choice=="Search":
    query = st.text_input("Search for products")
    top_n = st.slider("Number of Results",1,10,5)
    if st.button("Search", key="search"):
        result = search_product_pro(query, top_n)
        display_table(result)

elif choice=="Trending":
    st.subheader("Trending Products")
    trending = products.sort_values('rating',ascending=False).head(5).copy()
    trending['reason'] = "Trending Product"
    display_table(trending)

elif choice=="Top Products":
    st.subheader("Top Products")
    top_products = products.sort_values('rating',ascending=False).head(10).copy()
    top_products['reason'] = "Top Rated Product"
    fig = px.bar(top_products,x='name',y='rating',color='category',text='rating',title="Top Products")
    fig.update_traces(textposition='outside')
    st.plotly_chart(fig,use_container_width=True)
    display_table(top_products)

elif choice=="Persona":
    user_list = ratings['user_id'].unique()
    selected_user = st.selectbox("Select User ID", user_list)
    top_n = st.slider("Number of Recommendations",1,10,5)
    if st.button("Show Persona Recommendations", key="persona"):
        result = persona_recommend(selected_user, top_n)
        display_table(result)
