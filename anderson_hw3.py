# ===========================================
# HW3: Working with XML and JSON Data
# Name: YourLastName
# ===========================================

import pandas as pd
import xml.etree.ElementTree as ET
import json
import numpy as np

# ------------------------------------------------------------
# PART 1: XML Parsing and Distance Calculations
# ------------------------------------------------------------

print("=== PART 1: XML Parsing (students_scores.xml) ===")

# 1.1 Parse XML and load into DataFrame
tree = ET.parse('students_scores.xml')
root = tree.getroot()

data = []
for student in root.findall('Student'):
    student_id = student.get('id')
    scores = {'ID': student_id}
    for subject in student:
        scores[subject.tag] = int(subject.text)
    data.append(scores)

df_students = pd.DataFrame(data)
df_students.set_index('ID', inplace=True)

print("\nStudent Scores DataFrame:")
print(df_students)

# 1.2 Distance Calculations
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

def manhattan_distance(a, b):
    return np.sum(np.abs(a - b))

def chebyshev_distance(a, b):
    return np.max(np.abs(a - b))

students = df_students.index.tolist()
distances = []

for i in range(len(students)):
    for j in range(i + 1, len(students)):
        s1, s2 = students[i], students[j]
        a, b = df_students.loc[s1], df_students.loc[s2]
        eu = euclidean_distance(a, b)
        ma = manhattan_distance(a, b)
        ch = chebyshev_distance(a, b)
        distances.append([s1, s2, eu, ma, ch])

df_distances = pd.DataFrame(distances, columns=['Student 1', 'Student 2', 'Euclidean', 'Manhattan', 'Chebyshev'])

print("\nPairwise Distance Calculations:")
print(df_distances.round(2))

print("\nAnalysis:")
print("• Euclidean distance captures overall magnitude differences.")
print("• Manhattan measures total deviations across all subjects.")
print("• Chebyshev shows the largest single-subject difference.")
print("Note: If one subject (e.g., Chemistry) had a different scale, "
      "it would dominate distances unless data are normalized.")

# ------------------------------------------------------------
# PART 2: JSON Parsing and Similarity Calculations
# ------------------------------------------------------------

print("\n=== PART 2: JSON Parsing (movies.json) ===")

# 2.1 Load JSON into DataFrame
with open('movies.json', 'r') as f:
    data = json.load(f)

df_movies = pd.DataFrame(data).T

print("\nUser Preferences DataFrame:")
print(df_movies)

# 2.2 Binary Similarity Measures
def simple_matching_coefficient(a, b):
    matches = np.sum(a == b)
    return matches / len(a)

def hamming_distance(a, b):
    return np.sum(a != b)

def jaccard_similarity(a, b):
    intersection = np.sum((a == 1) & (b == 1))
    union = np.sum((a == 1) | (b == 1))
    return intersection / union if union != 0 else 0

users = df_movies.index.tolist()
similarities = []

for i in range(len(users)):
    for j in range(i + 1, len(users)):
        u1, u2 = users[i], users[j]
        a, b = df_movies.loc[u1], df_movies.loc[u2]
        smc = simple_matching_coefficient(a, b)
        ham = hamming_distance(a, b)
        jac = jaccard_similarity(a, b)
        similarities.append([u1, u2, smc, ham, jac])

df_similarity = pd.DataFrame(similarities, columns=['User 1', 'User 2', 'SMC', 'Hamming', 'Jaccard'])

print("\nBinary Similarity Measures:")
print(df_similarity.round(2))

# 2.3 Cosine Similarity
def cosine_similarity(a, b):
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return dot / norm if norm != 0 else 0

cosine_data = []
for i in range(len(users)):
    for j in range(i + 1, len(users)):
        u1, u2 = users[i], users[j]
        a, b = df_movies.loc[u1], df_movies.loc[u2]
        cos = cosine_similarity(a, b)
        cosine_data.append([u1, u2, cos])

df_cosine = pd.DataFrame(cosine_data, columns=['User 1', 'User 2', 'Cosine Similarity'])

print("\nVector Similarity (Cosine):")
print(df_cosine.round(2))

print("\nAnalysis:")
print("• Jaccard is best when focusing only on liked genres (1’s).")
print("• SMC counts both likes and dislikes equally.")
print("• Jaccard differs from SMC because it ignores mutual dislikes, "
      "providing a truer measure of shared interests.")
