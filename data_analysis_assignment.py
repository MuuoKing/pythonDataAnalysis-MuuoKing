"""
Data Analysis Assignment
Objective: Load and analyze a dataset using pandas and create visualizations with matplotlib
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.datasets import load_iris
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=== Data Analysis Assignment ===\n")
    
    try:
        # Task 1: Load and Explore the Dataset
        print("Task 1: Loading and Exploring the Dataset")
        print("-" * 40)
        
        # Load the Iris dataset
        iris_data = load_iris()
        
        # Create a DataFrame
        df = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
        df['species'] = iris_data.target
        df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
        
        print("Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        print("\nFirst 5 rows of the dataset:")
        print(df.head())
        
        print("\nDataset structure and data types:")
        print(df.dtypes)
        
        print("\nChecking for missing values:")
        print(df.isnull().sum())
        
        print("\nDataset info:")
        print(df.info())
        
        # Task 2: Basic Data Analysis
        print("\n" + "="*50)
        print("Task 2: Basic Data Analysis")
        print("-" * 40)
        
        print("Basic statistics for numerical columns:")
        print(df.describe())
        
        print("\nGrouping by species and computing mean values:")
        species_means = df.groupby('species_name').mean()
        print(species_means)
        
        print("\nSpecies distribution:")
        print(df['species_name'].value_counts())
        
        # Additional analysis
        print("\nCorrelation matrix:")
        correlation_matrix = df.select_dtypes(include=[np.number]).corr()
        print(correlation_matrix)
        
        # Task 3: Data Visualization
        print("\n" + "="*50)
        print("Task 3: Creating Visualizations")
        print("-" * 40)
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig = plt.figure(figsize=(16, 12))
        
        # 1. Line Chart - Simulated time series data
        plt.subplot(2, 2, 1)
        
        # Create simulated time series data based on sepal length averages
        dates = pd.date_range(start='2023-01-01', periods=50, freq='W')
        np.random.seed(42)
        
        # Simulate seasonal trends for each species
        setosa_trend = 5.0 + 0.2 * np.sin(np.arange(50) * 2 * np.pi / 52) + np.random.normal(0, 0.1, 50)
        versicolor_trend = 5.9 + 0.3 * np.sin(np.arange(50) * 2 * np.pi / 52) + np.random.normal(0, 0.1, 50)
        virginica_trend = 6.6 + 0.25 * np.sin(np.arange(50) * 2 * np.pi / 52) + np.random.normal(0, 0.1, 50)
        
        plt.plot(dates, setosa_trend, label='Setosa', marker='o', markersize=3)
        plt.plot(dates, versicolor_trend, label='Versicolor', marker='s', markersize=3)
        plt.plot(dates, virginica_trend, label='Virginica', marker='^', markersize=3)
        
        plt.title('Simulated Sepal Length Trends Over Time', fontsize=14, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Average Sepal Length (cm)', fontsize=12)
        plt.legend()
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        # 2. Bar Chart - Average measurements by species
        plt.subplot(2, 2, 2)
        
        species_means_plot = df.groupby('species_name')[['sepal length (cm)', 'sepal width (cm)', 
                                                        'petal length (cm)', 'petal width (cm)']].mean()
        
        x = np.arange(len(species_means_plot.index))
        width = 0.2
        
        plt.bar(x - 1.5*width, species_means_plot['sepal length (cm)'], width, label='Sepal Length', alpha=0.8)
        plt.bar(x - 0.5*width, species_means_plot['sepal width (cm)'], width, label='Sepal Width', alpha=0.8)
        plt.bar(x + 0.5*width, species_means_plot['petal length (cm)'], width, label='Petal Length', alpha=0.8)
        plt.bar(x + 1.5*width, species_means_plot['petal width (cm)'], width, label='Petal Width', alpha=0.8)
        
        plt.title('Average Measurements by Species', fontsize=14, fontweight='bold')
        plt.xlabel('Species', fontsize=12)
        plt.ylabel('Length/Width (cm)', fontsize=12)
        plt.xticks(x, species_means_plot.index)
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        
        # 3. Histogram - Distribution of sepal length
        plt.subplot(2, 2, 3)
        
        colors = ['skyblue', 'lightcoral', 'lightgreen']
        species_names = ['setosa', 'versicolor', 'virginica']
        
        for i, species in enumerate(species_names):
            species_data = df[df['species_name'] == species]['sepal length (cm)']
            plt.hist(species_data, bins=15, alpha=0.7, label=species.capitalize(), 
                    color=colors[i], edgecolor='black', linewidth=0.5)
        
        plt.title('Distribution of Sepal Length by Species', fontsize=14, fontweight='bold')
        plt.xlabel('Sepal Length (cm)', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        
        # 4. Scatter Plot - Relationship between sepal and petal length
        plt.subplot(2, 2, 4)
        
        colors_scatter = ['red', 'blue', 'green']
        for i, species in enumerate(species_names):
            species_data = df[df['species_name'] == species]
            plt.scatter(species_data['sepal length (cm)'], species_data['petal length (cm)'], 
                       c=colors_scatter[i], label=species.capitalize(), alpha=0.7, s=50)
        
        plt.title('Sepal Length vs Petal Length', fontsize=14, fontweight='bold')
        plt.xlabel('Sepal Length (cm)', fontsize=12)
        plt.ylabel('Petal Length (cm)', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Add correlation coefficient
        correlation = df['sepal length (cm)'].corr(df['petal length (cm)'])
        plt.text(0.05, 0.95, f'Correlation: {correlation:.3f}', 
                transform=plt.gca().transAxes, fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        plt.show()
        
        # Additional Analysis and Findings
        print("\n" + "="*50)
        print("Key Findings and Observations")
        print("-" * 40)
        
        print("1. Dataset Overview:")
        print(f"   - Total samples: {len(df)}")
        print(f"   - Features: {len(df.columns)-2} numerical features")
        print(f"   - Classes: {df['species_name'].nunique()} species")
        print(f"   - No missing values detected")
        
        print("\n2. Statistical Insights:")
        print(f"   - Virginica has the largest average measurements")
        print(f"   - Setosa has the smallest petal measurements but wider sepals")
        print(f"   - Strong positive correlation between sepal and petal length ({correlation:.3f})")
        
        print("\n3. Distribution Patterns:")
        print("   - Each species shows distinct measurement ranges")
        print("   - Setosa is clearly separable from the other two species")
        print("   - Versicolor and Virginica show some overlap in measurements")
        
        print("\n4. Visualization Insights:")
        print("   - Bar chart reveals clear species differences")
        print("   - Histogram shows normal distribution patterns")
        print("   - Scatter plot demonstrates strong linear relationship")
        print("   - Time series simulation shows potential seasonal patterns")
        
        print("\nAnalysis completed successfully!")
        
    except FileNotFoundError as e:
        print(f"Error: Dataset file not found - {e}")
    except Exception as e:
        print(f"An error occurred during analysis: {e}")
        print("Please check your data and try again.")

if __name__ == "__main__":
    main()
