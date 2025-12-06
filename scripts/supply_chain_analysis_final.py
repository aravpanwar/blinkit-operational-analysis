#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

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

print("Data loaded successfully")

# 1. Supply Chain: ABC Inventory Analysis
print("Performing ABC Inventory Analysis...")

# Merge order items with products to get product details
supply_chain_data = pd.merge(order_items, products, on='product_id', how='left')

# Calculate revenue per product
product_performance = supply_chain_data.groupby(['product_id', 'product_name']).agg({
    'unit_price': 'sum',  # Total revenue from this product
    'quantity': 'sum'     # Total units sold
}).reset_index()

product_performance = product_performance.rename(columns={'unit_price': 'total_revenue'})
product_performance = product_performance.sort_values('total_revenue', ascending=False)

# Calculate cumulative percentages for ABC analysis
product_performance['cumulative_revenue_percent'] = (product_performance['total_revenue'].cumsum() / product_performance['total_revenue'].sum()) * 100

def scm_abc_classify(row):
    if row['cumulative_revenue_percent'] <= 80:
        return 'A-Critical'
    elif row['cumulative_revenue_percent'] <= 95:
        return 'B-Important'
    else:
        return 'C-Standard'

product_performance['inventory_priority'] = product_performance.apply(scm_abc_classify, axis=1)

# 2. Supply Chain: Delivery Performance Analysis
print("Analyzing Delivery Network Efficiency...")
delivery_times = delivery['delivery_time_minutes']
avg_delivery_time = delivery_times.mean()
on_time_delivery = len(delivery[delivery['delivery_time_minutes'] <= 30]) / len(delivery) * 100
late_deliveries = len(delivery[delivery['delivery_time_minutes'] > 30]) / len(delivery) * 100

# 3. Supply Chain: Inventory Turnover Analysis
print("Analyzing Inventory Turnover...")
# Calculate days of inventory based on sales rate and current stock
inventory_summary = inventory.groupby('product_id').agg({
    'stock_received': 'sum',
    'damaged_stock': 'sum'
}).reset_index()

# Merge with product performance to get sales data
inventory_turnover = pd.merge(inventory_summary, product_performance[['product_id', 'quantity', 'total_revenue']], on='product_id', how='left')
inventory_turnover['sell_through_rate'] = (inventory_turnover['quantity'] / inventory_turnover['stock_received']) * 100
inventory_turnover['damage_rate'] = (inventory_turnover['damaged_stock'] / inventory_turnover['stock_received']) * 100

# Generate Supply Chain Visualizations
print("Generating Supply Chain Dashboards...")

# Chart 1: Inventory Priority Classification (ABC Analysis)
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
plt.hist(delivery_times, bins=25, alpha=0.7, color='lightblue', edgecolor='black')
plt.axvline(30, color='red', linestyle='--', linewidth=2, label='SLA Threshold (30 min)')
plt.axvline(avg_delivery_time, color='orange', linestyle='--', linewidth=2, 
            label=f'Average: {avg_delivery_time:.1f} min')
plt.xlabel('Delivery Time (minutes)')
plt.ylabel('Number of Orders')
plt.title('Last-Mile Delivery Performance\n(Service Level Agreement Compliance)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(f'{output_dir}scm_delivery_sla.png', dpi=300, bbox_inches='tight')
plt.close()

# Chart 3: Strategic Product Portfolio
plt.figure(figsize=(14, 8))
top_scm_products = product_performance.head(15).copy()
top_scm_products['color'] = top_scm_products['inventory_priority'].map({
    'A-Critical': '#ff6b6b', 
    'B-Important': '#4ecdc4', 
    'C-Standard': '#45b7d1'
})

product_names = []
for idx, row in top_scm_products.iterrows():
    name = str(row['product_name'])[:25] + '...' if len(str(row['product_name'])) > 25 else str(row['product_name'])
    product_names.append(name)

plt.barh(range(len(top_scm_products)), top_scm_products['total_revenue'], 
         color=top_scm_products['color'], alpha=0.8)
plt.yticks(range(len(top_scm_products)), product_names)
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

# Chart 4: Inventory Performance Metrics
plt.figure(figsize=(12, 6))
inventory_sample = inventory_turnover.head(20)
x_pos = np.arange(len(inventory_sample))
width = 0.35

fig, ax = plt.subplots(figsize=(14, 8))
rects1 = ax.bar(x_pos - width/2, inventory_sample['sell_through_rate'], width, label='Sell-Through Rate (%)', color='green', alpha=0.7)
rects2 = ax.bar(x_pos + width/2, inventory_sample['damage_rate'], width, label='Damage Rate (%)', color='red', alpha=0.7)

ax.set_xlabel('Products')
ax.set_ylabel('Rate (%)')
ax.set_title('Inventory Performance Metrics\n(Sell-Through vs Damage Rates)')
ax.set_xticks(x_pos)
ax.set_xticklabels([f"Product {int(id)}" for id in inventory_sample['product_id']], rotation=45)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}scm_inventory_performance.png', dpi=300, bbox_inches='tight')
plt.close()

# Supply Chain Executive Summary
print("\n" + "="*70)
print("BLINKIT SUPPLY CHAIN MANAGEMENT ANALYSIS")
print("="*70)

print(f"\nSUPPLY CHAIN METRICS:")
print(f"   Total Products: {len(products):,}")
print(f"   Total Orders: {len(orders):,}")
print(f"   Order Items: {len(order_items):,}")
print(f"   Delivery Records: {len(delivery):,}")
print(f"   Inventory Records: {len(inventory):,}")

print(f"\nINVENTORY MANAGEMENT (ABC ANALYSIS):")
a_items = len(product_performance[product_performance['inventory_priority'] == 'A-Critical'])
b_items = len(product_performance[product_performance['inventory_priority'] == 'B-Important'])
c_items = len(product_performance[product_performance['inventory_priority'] == 'C-Standard'])
total_analyzed = len(product_performance)

print(f"   A-Critical Items: {a_items} products ({a_items/total_analyzed*100:.1f}% of items, 80% of revenue)")
print(f"   B-Important Items: {b_items} products ({b_items/total_analyzed*100:.1f}% of items, 15% of revenue)")
print(f"   C-Standard Items: {c_items} products ({c_items/total_analyzed*100:.1f}% of items, 5% of revenue)")

print(f"\nLOGISTICS PERFORMANCE:")
print(f"   Average Delivery Time: {avg_delivery_time:.1f} minutes")
print(f"   On-Time Delivery Rate (<30 min): {on_time_delivery:.1f}%")
print(f"   Late Deliveries (>30 min): {late_deliveries:.1f}%")
print(f"   Delivery Time Range: {delivery_times.min():.1f} - {delivery_times.max():.1f} minutes")

print(f"\nINVENTORY PERFORMANCE:")
avg_sell_through = inventory_turnover['sell_through_rate'].mean()
avg_damage = inventory_turnover['damage_rate'].mean()
print(f"   Average Sell-Through Rate: {avg_sell_through:.1f}%")
print(f"   Average Damage Rate: {avg_damage:.1f}%")

print(f"\nSUPPLY CHAIN INSIGHTS:")
print(f"   Focus 80% of inventory management effort on {a_items} A-class products")
print(f"   {late_deliveries:.1f}% of deliveries require logistics optimization")
print(f"   Inventory damage rate of {avg_damage:.1f}% indicates potential storage issues")

print(f"\nSUPPLY CHAIN RECOMMENDATIONS:")
print(f"   1. Implement daily monitoring for {a_items} A-Critical items")
print(f"   2. Optimize delivery routes to reduce {late_deliveries:.1f}% late deliveries")
print(f"   3. Apply different reorder points for A/B/C product categories")
print(f"   4. Investigate root causes of {avg_damage:.1f}% inventory damage rate")
print(f"   5. Focus warehouse space allocation on high-priority A items")

print(f"\nANALYSIS COMPLETE")
print(f"Supply chain dashboards saved to: {output_dir}")
print("="*70)
