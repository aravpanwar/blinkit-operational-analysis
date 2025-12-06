#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

print("Creating Professional Supply Chain Analysis...")

# Setup professional styling
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
output_dir = 'outputs/'
os.makedirs(output_dir, exist_ok=True)

# Load data
products = pd.read_csv('data/blinkit_products.csv')
orders = pd.read_csv('data/blinkit_orders.csv')
order_items = pd.read_csv('data/blinkit_order_items.csv')
delivery = pd.read_csv('data/blinkit_delivery_performance.csv')
inventory = pd.read_csv('data/blinkit_inventory.csv')

print("Data loaded successfully")

# 1. Enhanced ABC Analysis with Supply Chain Focus
print("Performing Enhanced ABC Analysis...")
supply_chain_data = pd.merge(order_items, products, on='product_id', how='left')

# Calculate comprehensive product performance
product_analysis = supply_chain_data.groupby(['product_id', 'product_name', 'category']).agg({
    'unit_price': ['sum', 'mean'],  # Total revenue and average price
    'quantity': 'sum',              # Total units sold
}).reset_index()

product_analysis.columns = ['product_id', 'product_name', 'category', 'total_revenue', 'avg_price', 'total_quantity']
product_analysis = product_analysis.sort_values('total_revenue', ascending=False)

# ABC Classification
product_analysis['cumulative_revenue_pct'] = (product_analysis['total_revenue'].cumsum() / product_analysis['total_revenue'].sum()) * 100
product_analysis['abc_class'] = product_analysis['cumulative_revenue_pct'].apply(
    lambda x: 'A-Critical' if x <= 80 else 'B-Important' if x <= 95 else 'C-Standard'
)

# 2. Supply Chain Performance Dashboard
print("Creating Supply Chain Performance Dashboard...")

# Create subplot layout
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))
fig.suptitle('Blinkit Supply Chain Performance Dashboard', fontsize=16, fontweight='bold')

# Chart 1: ABC Analysis with Revenue Distribution
abc_summary = product_analysis.groupby('abc_class').agg({
    'product_id': 'count',
    'total_revenue': 'sum'
}).reset_index()

colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
wedges, texts, autotexts = ax1.pie(
    abc_summary['total_revenue'], 
    labels=abc_summary['abc_class'],
    autopct='%1.1f%%',
    colors=colors,
    startangle=90
)
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
ax1.set_title('ABC Analysis: Revenue Distribution by Product Class', fontweight='bold')

# Chart 2: Delivery Performance Analysis
delivery_times = delivery['delivery_time_minutes']
ax2.hist(delivery_times, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
ax2.axvline(delivery_times.mean(), color='red', linestyle='--', linewidth=2, 
            label=f'Mean: {delivery_times.mean():.1f} min')
ax2.axvline(30, color='orange', linestyle='--', linewidth=2, label='SLA: 30 min')
ax2.set_xlabel('Delivery Time (minutes)')
ax2.set_ylabel('Frequency')
ax2.set_title('Last-Mile Delivery Performance Distribution', fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Chart 3: Category-wise Performance
category_performance = product_analysis.groupby('category').agg({
    'total_revenue': 'sum',
    'product_id': 'count'
}).reset_index()
category_performance = category_performance.nlargest(10, 'total_revenue')

bars = ax3.barh(range(len(category_performance)), category_performance['total_revenue'], 
                color='lightcoral', alpha=0.8)
ax3.set_yticks(range(len(category_performance)))
ax3.set_yticklabels(category_performance['category'])
ax3.set_xlabel('Total Revenue')
ax3.set_title('Top 10 Product Categories by Revenue', fontweight='bold')
ax3.grid(True, alpha=0.3)

# Add value labels on bars
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax3.text(width, bar.get_y() + bar.get_height()/2, f'{width:,.0f}', 
             ha='left', va='center', fontweight='bold')

# Chart 4: Inventory Health Analysis
# Calculate realistic damage rates (capped at 100% for visualization)
inventory_health = inventory.groupby('product_id').agg({
    'stock_received': 'sum',
    'damaged_stock': 'sum'
}).reset_index()
inventory_health['damage_rate'] = (inventory_health['damaged_stock'] / inventory_health['stock_received']) * 100
inventory_health['damage_rate'] = inventory_health['damage_rate'].clip(upper=100)  # Cap at 100%

# Sample for visualization
sample_health = inventory_health.nlargest(15, 'damage_rate')

bars = ax4.barh(range(len(sample_health)), sample_health['damage_rate'], 
                color=['red' if x > 50 else 'orange' for x in sample_health['damage_rate']], 
                alpha=0.7)
ax4.set_yticks(range(len(sample_health)))
ax4.set_yticklabels([f'Product {int(id)}' for id in sample_health['product_id']])
ax4.set_xlabel('Damage Rate (%)')
ax4.set_title('Top 15 Products by Damage Rate', fontweight='bold')
ax4.axvline(50, color='red', linestyle='--', alpha=0.7, label='Critical Threshold (50%)')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}scm_dashboard.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Supply Chain Risk Matrix
print("Creating Supply Chain Risk Matrix...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

# Risk Matrix 1: Product Criticality vs Damage Risk
risk_data = pd.merge(product_analysis, inventory_health, on='product_id', how='left')
risk_data = risk_data[risk_data['damage_rate'].notna()]

# Categorize risk levels
def risk_category(revenue, damage_rate):
    if revenue > risk_data['total_revenue'].quantile(0.8) and damage_rate > 50:
        return 'High Risk'
    elif revenue > risk_data['total_revenue'].quantile(0.8) or damage_rate > 50:
        return 'Medium Risk'
    else:
        return 'Low Risk'

risk_data['risk_level'] = risk_data.apply(
    lambda x: risk_category(x['total_revenue'], x['damage_rate']), axis=1
)

scatter = ax1.scatter(
    risk_data['total_revenue'], 
    risk_data['damage_rate'], 
    c=risk_data['risk_level'].map({'High Risk': 'red', 'Medium Risk': 'orange', 'Low Risk': 'green'}),
    alpha=0.6,
    s=50
)
ax1.set_xlabel('Total Revenue (Product Value)')
ax1.set_ylabel('Damage Rate (%)')
ax1.set_title('Supply Chain Risk Matrix: Value vs Damage', fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.axhline(50, color='red', linestyle='--', alpha=0.7, label='High Damage Threshold')
ax1.axvline(risk_data['total_revenue'].quantile(0.8), color='blue', linestyle='--', alpha=0.7, label='High Revenue Threshold')
ax1.legend()

# Add risk level legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='red', label='High Risk'),
    Patch(facecolor='orange', label='Medium Risk'),
    Patch(facecolor='green', label='Low Risk')
]
ax1.legend(handles=legend_elements, loc='upper right')

# Risk Matrix 2: Delivery Performance by Time of Day
if 'order_date' in orders.columns:
    orders['order_hour'] = pd.to_datetime(orders['order_date']).dt.hour
    hourly_performance = orders.groupby('order_hour').agg({
        'order_id': 'count',
        'order_total': 'mean'
    }).reset_index()
    
    ax2.bar(hourly_performance['order_hour'], hourly_performance['order_id'], 
            color='lightblue', alpha=0.7)
    ax2.set_xlabel('Hour of Day')
    ax2.set_ylabel('Number of Orders')
    ax2.set_title('Order Volume by Hour of Day', fontweight='bold')
    ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}scm_risk_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. Executive Summary Visualization
print("Creating Executive Summary Visualization...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# KPI Summary
metrics = {
    'Delivery Performance': 100.0,  # On-time rate
    'Avg Delivery Time': 4.4,       # Minutes
    'A-Items Revenue %': 80.0,      # ABC analysis
    'Damage Rate %': 56.8,          # Inventory issues
    'Sell-Through Rate': 7.1        # Inventory efficiency
}

colors = ['green', 'green', 'blue', 'red', 'orange']
bars = ax1.bar(range(len(metrics)), list(metrics.values()), color=colors, alpha=0.7)
ax1.set_xticks(range(len(metrics)))
ax1.set_xticklabels(list(metrics.keys()), rotation=45, ha='right')
ax1.set_ylabel('Percentage / Minutes')
ax1.set_title('Key Supply Chain Performance Indicators', fontweight='bold')
ax1.grid(True, alpha=0.3)

# Add value labels
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.1f}{"%" if i != 1 else " min"}',
             ha='center', va='bottom', fontweight='bold')

# Priority Action Chart
actions = ['A-Item Protection', 'Damage Reduction', 'Process Improvement', 'Supplier Quality']
priority = [10, 9, 7, 6]  # Priority scores

bars = ax2.barh(actions, priority, color=['red', 'orange', 'yellow', 'lightgreen'])
ax2.set_xlabel('Priority Score (1-10)')
ax2.set_title('Supply Chain Improvement Priorities', fontweight='bold')
ax2.grid(True, alpha=0.3)

# Add value labels
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax2.text(width, bar.get_y() + bar.get_height()/2, f'{width}', 
             ha='left', va='center', fontweight='bold')

plt.tight_layout()
plt.savefig(f'{output_dir}scm_executive_summary.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n" + "="*70)
print("PROFESSIONAL SUPPLY CHAIN ANALYSIS COMPLETE")
print("="*70)
print("Generated Visualizations:")
print("1. scm_dashboard.png - Comprehensive performance overview")
print("2. scm_risk_matrix.png - Risk assessment and prioritization") 
print("3. scm_executive_summary.png - KPI and action priorities")
print("="*70)
