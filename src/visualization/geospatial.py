"""
Geospatial visualization tools.
"""

import geopandas as gpd
import matplotlib.pyplot as plt
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class GeospatialVisualizer:
    """
    Handles geospatial data visualization.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize visualizer.
        
        Args:
            figsize: Default figure size
        """
        self.figsize = figsize
    
    def plot_fields(self, gdf: gpd.GeoDataFrame, 
                   color_column: Optional[str] = None,
                   title: str = "Agricultural Fields",
                   cmap: str = 'tab20',
                   show_legend: bool = True,
                   figsize: Optional[Tuple[int, int]] = None):
        """
        Plot agricultural fields from GeoDataFrame.
        
        Args:
            gdf: GeoDataFrame with field geometries
            color_column: Column to use for coloring (None for uniform color)
            title: Plot title
            cmap: Colormap name
            show_legend: Whether to show legend
            figsize: Figure size (uses default if None)
        """
        figsize = figsize or self.figsize
        
        fig, ax = plt.subplots(figsize=figsize)
        
        if color_column and color_column in gdf.columns:
            gdf.plot(column=color_column, ax=ax, cmap=cmap, 
                    legend=show_legend, legend_kwds={'loc': 'upper left'})
        else:
            gdf.plot(ax=ax, color='green', alpha=0.6)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        
        plt.tight_layout()
        plt.show()
        
        print(f"✅ Plotted {len(gdf)} fields")
    
    def plot_crop_distribution(self, gdf: gpd.GeoDataFrame,
                              crop_column: str = 'EC_hcat_n',
                              title: str = "Crop Distribution",
                              figsize: Optional[Tuple[int, int]] = None):
        """
        Plot spatial distribution of crops.
        
        Args:
            gdf: GeoDataFrame with crop data
            crop_column: Column containing crop types
            title: Plot title
            figsize: Figure size
        """
        if crop_column not in gdf.columns:
            raise ValueError(f"Column '{crop_column}' not found")
        
        self.plot_fields(gdf, color_column=crop_column, 
                        title=title, figsize=figsize)
    
    def plot_country_comparison(self, gdfs: dict,
                               crop_column: str = 'EC_hcat_n',
                               figsize: Tuple[int, int] = (18, 6)):
        """
        Plot side-by-side comparison of multiple countries.
        
        Args:
            gdfs: Dictionary mapping country names to GeoDataFrames
            crop_column: Column containing crop types
            figsize: Figure size
        """
        n_countries = len(gdfs)
        fig, axes = plt.subplots(1, n_countries, figsize=figsize)
        
        if n_countries == 1:
            axes = [axes]
        
        for ax, (country, gdf) in zip(axes, gdfs.items()):
            gdf.plot(column=crop_column, ax=ax, cmap='tab20', 
                    legend=False)
            ax.set_title(country, fontsize=12, fontweight='bold')
            ax.set_xlabel('Longitude')
            ax.set_ylabel('Latitude')
        
        plt.tight_layout()
        plt.show()
        
        print(f"✅ Plotted {n_countries} countries")
    
    def plot_field_statistics(self, gdf: gpd.GeoDataFrame,
                             area_column: str = 'area'):
        """
        Plot field area statistics.
        
        Args:
            gdf: GeoDataFrame with field data
            area_column: Column containing area values
        """
        if area_column not in gdf.columns:
            # Calculate area if not present
            gdf[area_column] = gdf.geometry.area
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        gdf[area_column].hist(bins=50, ax=axes[0], edgecolor='black')
        axes[0].set_title('Field Area Distribution')
        axes[0].set_xlabel('Area')
        axes[0].set_ylabel('Frequency')
        
        # Box plot
        gdf.boxplot(column=area_column, ax=axes[1])
        axes[1].set_title('Field Area Box Plot')
        axes[1].set_ylabel('Area')
        
        plt.tight_layout()
        plt.show()
        
        # Print statistics
        print("\n📊 Field Area Statistics:")
        print(f"   Mean:   {gdf[area_column].mean():.2f}")
        print(f"   Median: {gdf[area_column].median():.2f}")
        print(f"   Min:    {gdf[area_column].min():.2f}")
        print(f"   Max:    {gdf[area_column].max():.2f}")
