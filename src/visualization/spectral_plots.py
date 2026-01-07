"""
Spectral data visualization tools.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class SpectralPlotter:
    """
    Creates visualizations for spectral band data.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 6)):
        """
        Initialize plotter.
        
        Args:
            figsize: Default figure size
        """
        self.figsize = figsize
        sns.set_style("whitegrid")
    
    def plot_band_distributions(self, df: pd.DataFrame,
                                band_columns: Optional[List[str]] = None,
                                n_bands: int = 13,
                                figsize: Optional[Tuple[int, int]] = None):
        """
        Plot distribution of spectral bands.
        
        Args:
            df: DataFrame with band data
            band_columns: List of band column names
            n_bands: Number of bands (if band_columns not provided)
            figsize: Figure size
        """
        if band_columns is None:
            band_columns = [f'banda_{i+1}' for i in range(n_bands)]
        
        figsize = figsize or self.figsize
        
        # Calculate grid dimensions
        n_cols = 4
        n_rows = (len(band_columns) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 3))
        axes = axes.flatten()
        
        for idx, band in enumerate(band_columns):
            if band in df.columns:
                axes[idx].hist(df[band], bins=50, edgecolor='black', alpha=0.7)
                axes[idx].set_title(band)
                axes[idx].set_xlabel('Value')
                axes[idx].set_ylabel('Frequency')
        
        # Hide unused subplots
        for idx in range(len(band_columns), len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('Spectral Band Distributions', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.show()
    
    def plot_band_correlations(self, df: pd.DataFrame,
                              band_columns: Optional[List[str]] = None,
                              n_bands: int = 13,
                              figsize: Tuple[int, int] = (10, 8)):
        """
        Plot correlation matrix of spectral bands.
        
        Args:
            df: DataFrame with band data
            band_columns: List of band column names
            n_bands: Number of bands
            figsize: Figure size
        """
        if band_columns is None:
            band_columns = [f'banda_{i+1}' for i in range(n_bands)]
        
        # Calculate correlations
        corr_matrix = df[band_columns].corr()
        
        # Plot heatmap
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', 
                   center=0, square=True, ax=ax,
                   cbar_kws={'label': 'Correlation'})
        ax.set_title('Spectral Band Correlations', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
    
    def plot_spectral_signatures(self, df: pd.DataFrame,
                                 label_column: str = 'etiqueta',
                                 n_samples_per_class: int = 10,
                                 band_columns: Optional[List[str]] = None,
                                 n_bands: int = 13,
                                 classes: Optional[List[str]] = None,
                                 figsize: Optional[Tuple[int, int]] = None):
        """
        Plot spectral signatures for different crop classes.
        
        Args:
            df: DataFrame with spectral data
            label_column: Column containing class labels
            n_samples_per_class: Number of samples to plot per class
            band_columns: List of band column names
            n_bands: Number of bands
            classes: Specific classes to plot (None for top 5)
            figsize: Figure size
        """
        if band_columns is None:
            band_columns = [f'banda_{i+1}' for i in range(n_bands)]
        
        figsize = figsize or (14, 8)
        
        # Select classes to plot
        if classes is None:
            # Get top 5 most common classes
            classes = df[label_column].value_counts().head(5).index.tolist()
        
        fig, ax = plt.subplots(figsize=figsize)
        
        for crop_class in classes:
            # Get samples for this class
            class_data = df[df[label_column] == crop_class]
            
            if len(class_data) > n_samples_per_class:
                class_data = class_data.sample(n_samples_per_class, random_state=42)
            
            # Plot mean spectral signature with std
            mean_signature = class_data[band_columns].mean()
            std_signature = class_data[band_columns].std()
            
            x = range(len(band_columns))
            ax.plot(x, mean_signature, marker='o', label=crop_class, linewidth=2)
            ax.fill_between(x, 
                           mean_signature - std_signature,
                           mean_signature + std_signature,
                           alpha=0.2)
        
        ax.set_xlabel('Spectral Band', fontsize=12)
        ax.set_ylabel('Reflectance Value', fontsize=12)
        ax.set_title('Mean Spectral Signatures by Crop Type', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(band_columns)))
        ax.set_xticklabels(band_columns, rotation=45)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_class_distribution(self, df: pd.DataFrame,
                               label_column: str = 'etiqueta',
                               top_n: int = 20,
                               figsize: Tuple[int, int] = (12, 6)):
        """
        Plot distribution of crop classes.
        
        Args:
            df: DataFrame with labels
            label_column: Column containing class labels
            top_n: Number of top classes to show
            figsize: Figure size
        """
        class_counts = df[label_column].value_counts().head(top_n)
        
        fig, ax = plt.subplots(figsize=figsize)
        class_counts.plot(kind='barh', ax=ax, color='steelblue', edgecolor='black')
        
        ax.set_xlabel('Number of Samples', fontsize=12)
        ax.set_ylabel('Crop Type', fontsize=12)
        ax.set_title(f'Top {top_n} Crop Classes Distribution', 
                    fontsize=14, fontweight='bold')
        
        # Add value labels
        for i, v in enumerate(class_counts.values):
            ax.text(v + max(class_counts) * 0.01, i, f'{v:,}', 
                   va='center', fontsize=9)
        
        plt.tight_layout()
        plt.show()
    
    def plot_pca_variance(self, explained_variance_ratio: np.ndarray,
                         figsize: Tuple[int, int] = (10, 5)):
        """
        Plot PCA explained variance.
        
        Args:
            explained_variance_ratio: Array of explained variance ratios
            figsize: Figure size
        """
        cumsum = np.cumsum(explained_variance_ratio)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Individual variance
        ax1.bar(range(1, len(explained_variance_ratio) + 1), 
               explained_variance_ratio, edgecolor='black')
        ax1.set_xlabel('Principal Component')
        ax1.set_ylabel('Explained Variance Ratio')
        ax1.set_title('Variance Explained by Each PC')
        
        # Cumulative variance
        ax2.plot(range(1, len(cumsum) + 1), cumsum, marker='o', linewidth=2)
        ax2.axhline(y=0.95, color='r', linestyle='--', label='95% threshold')
        ax2.set_xlabel('Number of Components')
        ax2.set_ylabel('Cumulative Explained Variance')
        ax2.set_title('Cumulative Variance Explained')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
