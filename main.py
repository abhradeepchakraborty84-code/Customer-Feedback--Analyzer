
import pandas as pd
import matplotlib.pyplot as plt
import re

# 1. Load CSV file
df = pd.read_csv("data/feedback.csv")

# 2. Convert feedback text to lowercase
df["Feedback"] = df["Feedback"].fillna("").str.lower()

# 3. Display original dataset
print("========== ORIGINAL DATASET ==========")
print(df)

# 4. Display dataset information
print("\n========== DATASET INFORMATION ==========")
df.info()

# 5. Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# 6. Rating analysis
ratings = df["Rating"]

average_rating = ratings.mean()
highest_rating = ratings.max()
lowest_rating = ratings.min()
total_reviews = ratings.count()

print("\n========== RATING ANALYSIS ==========")
print("Average rating:", round(average_rating, 2))
print("Highest rating:", highest_rating)
print("Lowest rating:", lowest_rating)
print("Total reviews:", total_reviews)


# 7. Define positive and negative keywords
positive_words = [
    "good",
    "excellent",
    "amazing",
    "great",
    "love"
]

negative_words = [
    "bad",
    "terrible",
    "poor",
    "worst",
    "hate"
]


# 8. Sentiment analysis function
def get_sentiment(feedback):

    # Extract words and ignore punctuation
    words = re.findall(r"\b\w+\b", feedback)

    positive_count = sum(word in positive_words for word in words)
    negative_count = sum(word in negative_words for word in words)

    if positive_count > negative_count:
        return "Positive"

    elif negative_count > positive_count:
        return "Negative"

    else:
        return "Neutral"


# 9. Apply sentiment analysis
df["Sentiment"] = df["Feedback"].apply(get_sentiment)


# 10. Display final dataset
print("\n========== ANALYZED DATASET ==========")
print(df)


# 11. Count sentiment categories
sentiment_counts = df["Sentiment"].value_counts()

print("\n========== SENTIMENT DISTRIBUTION ==========")
print(sentiment_counts)


# 12. Count positive and negative keyword occurrences
positive_keyword_count = 0
negative_keyword_count = 0

for feedback in df["Feedback"]:

    words = re.findall(r"\b\w+\b", feedback)

    for word in words:

        if word in positive_words:
            positive_keyword_count += 1

        elif word in negative_words:
            negative_keyword_count += 1


print("\n========== KEYWORD ANALYSIS ==========")
print("Positive keyword occurrences:", positive_keyword_count)
print("Negative keyword occurrences:", negative_keyword_count)


# 13. Display negative feedback
negative_feedback = df[df["Sentiment"] == "Negative"]

print("\n========== NEGATIVE CUSTOMER REVIEWS ==========")
print(negative_feedback[["Customer", "Feedback", "Rating"]])


# 14. Find customers who gave low ratings
low_ratings = df[df["Rating"] <= 3]

print("\n========== LOW RATING REVIEWS ==========")
print(low_ratings[["Customer", "Rating", "Feedback"]])


# 15. Create summary chart
chart_data = pd.Series(
    {
        "Positive Keywords": positive_keyword_count,
        "Negative Keywords": negative_keyword_count
    }
)

plt.figure(figsize=(7, 5))

chart_data.plot(
    kind="bar",
    title="Positive vs Negative Keyword Occurrences"
)

plt.xlabel("Keyword Category")
plt.ylabel("Number of Occurrences")
plt.xticks(rotation=0)

plt.tight_layout()

# Save chart
plt.savefig("output/sentiment_chart.png", dpi=150)

plt.show()


# 16. Export analyzed dataset
df.to_csv("output/analyzed_feedback.csv", index=False)

print("\nAnalyzed data exported successfully!")
print("Chart saved successfully!")
