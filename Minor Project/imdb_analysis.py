import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def run_imdb_analysis():
    file_path = 'IMDB-Movie-Data.csv' 
    
    try:
        data = pd.read_csv(file_path)
        print("Dataset loaded successfully!")
    except FileNotFoundError:
        print(f"Error: Could not find '{file_path}'. Please ensure the dataset is in the same folder as this script.")
        return

    print("\n--- Top 5 Rated Movies Overall ---")
    top_5_overall = data.sort_values(by='Rating', ascending=False).head(5)
    print(top_5_overall[['Title', 'Rating', 'Director', 'Year', 'Genre']].to_string(index=False))

    print("\n--- Top 10 Rated Movies in Comedy Genre ---")
    comedy_movies = data[data['Genre'].str.contains('Comedy', na=False, case=False)]
    top_10_comedy = comedy_movies.sort_values(by='Rating', ascending=False).head(10)
    print(top_10_comedy[['Title', 'Rating', 'Director', 'Year', 'Genre']].to_string(index=False))

    plt.figure(figsize=(10, 5))
    sns.barplot(x='Rating', y='Title', data=top_5_overall, palette='viridis')
    plt.title('Top 5 Highest Rated Movies on IMDB')
    plt.xlabel('IMDB Rating')
    plt.ylabel('Movie Title')
    plt.xlim(8.0, 10.0) 
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_imdb_analysis()