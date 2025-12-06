#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("Starting Blinkit Supply Chain Analysis...")

# Setup
output_dir = 'outputs/'
os.makedirs(output_dir, exist_ok=True)

# Load data
print("Loading supply chain data...")
products = pd.read_csv('data/blinkit_products.csv')
orders = pd.read_csv('data/blinkit_orders.csv')
order_items = pd.read_csv('data/blinkit_order_items.csv')
delivery = pd.read_csv('data/blinkit_delivery_performance.csv')
inventory = pd.read_csv('data/blinkit_inventory.csv')

print("Supply chain data loaded successfully")

# 1. Supply Chain: Inventory Turnover Analysis
print("Analyzing Inventory Turnover...")
supply_chain_data = pd.merge(order_items, products, on='product_id', how='left')
supply_chain_data = pd.merge(supply_chain_data, inventory, on='product_id', how='left')

# ABC Analysis for Inventory Prioritization
product_performance = supply_chain_data.groupby('product_id').agg({
    'price': 'sum',
    'product_name': 'first',
    'quantity_x': 'sum'
}).reset_index()

product_performance = product_performance.sort_values('price', ascending=False)
product_performance['revenue_percent'] = (product_performance['price'].cumsum() / product_performance['price'].sum()) * 100

def scm_abc_classify(row):
    if row['revenue_percent'] <= 80:
        return 'A-Critical'
    elif row['revenue_percent'] <= 95:
        return 'B-Important'
    else:
        return 'C-Standard'

product_performance['inventory_priority'] = product_performance.apply(scm_abc_classify, axis=1)

# 2. Supply Chain: Delivery Network Efficiency
print("Analyzing Delivery Network...")
delivery_efficiency = delivery['delivery_time_minutes'].describe()
on_time_delivery = len(delivery[delivery['delivery_time_minutes'] <= 30]) / len(delivery) * 100

# 3. Supply Chain: Stock-out Risk Analysis
print("Analyzing Stock-out Risks...")
if 'stock_quantity' in inventory.columns:
    low_stock_products = len(inventory[inventory['stock_quantity'] < 10])
    stock_out_risk = (low_stock_products / len(inventory)) * 100
else:
    low_stock_products = "N/A"
    stock_out_risk = "N/A"

# Supply Chain Visualizations
print("Generating Supply Chain Dashboards...")

# Chart 1: Inventory Priority Classification
plt.figure(figsize=(10, 6))
priority_counts = product_performance['inventory_priority'].value_counts()
colors = ['#ff6b6b', '#4ecdc4', '#45b7d1']
plt.pie(priority_counts.values, labels=priority_counts.index, autopct='%1.1f%%', 
        colors=colors, startangle=90)
plt.title('Inventory Priority Classification\n(ABC Analysis for Stock Management)')
plt.savefig(f'{output_dir}scm_inventory_priority.png', dpi=300, bbox_inches='tight')
plt.close()

# Chart 2: Delivery Performance SLA
plt.figure(figsize=(12, 6))
delivery_times = delivery['delivery_time_minutes'].dropna()
plt.hist(delivery_times, bins=25, alpha=0.7, color='lightblue', edgecolor='black')
plt.axvline(30, color='red', linestyle='--', linewidth=2, label='SLA Threshold (30 min)')
plt.axvline(delivery_times.mean(), color='orange', linestyle='--', linewidth=2, 
            label=f'Average: {delivery_times.mean():.1f} min')
plt.xlabel('Delivery Time (minutes)')
plt.ylabel('Number of Orders')
plt.title('Last-Mile Delivery Performance\n(Service Level Agreement Compliance)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(f'{output_dir}scm_delivery_sla.png', dpi=300, bbox_inches='tight')
plt.close()

# Chart 3: Supply Chain Product Portfolio
plt.figure(figsize=(14, 8))
top_scm_products = product_performance.head(15).copy()
top_scm_products['color'] = top_scm_products['inventory_priority'].map({
    'A-Critical': '#ff6b6b', 
    'B-Important': '#4ecdc4', 
    'C-Standard': '#45b7d1'
})

bars = plt.barh(range(len(top_scm_products)), top_scm_products['price'], 
                color=top_scm_products['color'], alpha=0.8)
plt.yticks(range(len(top_scm_products)), 
           [f"{name[:20]}..." if len(name) > 20 else name for name in top_scm_products['product_name']])
plt.xlabel('Total Revenue ($)')
plt.title('Strategic Product Portfolio\n(Color-coded by Inventory Priority)')
plt.gca().invert_yaxis()

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#ff6b6b', label='A-Critical (Top 80% Revenue)'),
    Patch(facecolor='#4ecdc4', label='B-Important (Next 15% Revenue)'),
    Patch(facecolor='#45b7d1', label='C-Standard (Bottom 5% Revenue)')
]
plt.legend(handles=legend_elements, loc='lower right')
plt.tight_layout()
plt.savefig(f'{output_dir}scm_product_portfolio.png', dpi=300, bbox_inches='tight')
plt.close()

# Supply Chain Executive Summary
print("\n" + "="*70)
print("BLINKIT SUPPLY CHAIN MANAGEMENT ANALYSIS")
print("="*70)

print(f"\nSUPPLY CHAIN METRICS:")
print(f"   Total Products in Supply Chain: {len(products):,}")
print(f"   Total Orders Processed: {len(orders):,}")
print(f"   Delivery Network Size: {len(delivery):,} records")

print(f"\nINVENTORY MANAGEMENT:")
a_items = len(product_performance[product_performance['inventory_priority'] == 'A-Critical'])
b_items = len(product_performance[product_performance['inventory_priority'] == 'B-Important'])
c_items = len(product_performance[product_performance['inventory_priority'] == 'C-Standard'])
print(f"   A-Critical Items: {a_items} products (Require tight inventory control)")
print(f"   B-Important Items: {b_items} products (Moderate management)")
print(f"   C-Standard Items: {c_items} products (Basic inventory management)")

print(f"\nLOGISTICS PERFORMANCE:")
print(f"   Average Delivery Time: {delivery_times.mean():.1f} minutes")
print(f"   On-Time Delivery Rate (<30 min): {on_time_delivery:.1f}%")
print(f"   Delivery Time Range: {delivery_times.min():.1f} - {delivery_times.max():.1f} minutes")

print(f"\nSUPPLY CHAIN INSIGHTS:")
print(f"   Focus Area: {a_items} critical products drive 80% of revenue")
print(f"   Logistics: {100-on_time_delivery:.1f}% deliveries miss 30-minute SLA")
print(f"   Strategy: Implement differentiated inventory policies by ABC class")

print(f"\nSUPPLY CHAIN RECOMMENDATIONS:")
print(f"   1. Implement daily monitoring for A-Critical items")
print(f"   2. Optimize delivery routes to improve SLA compliance")
print(f"   3. Apply different reorder points for A/B/C product categories")
print(f"   4. Focus warehouse space allocation on high-priority items")

print(f"\nANALYSIS COMPLETE")
print(f"Supply chain dashboards saved to: {output_dir}")
print("="*70)
