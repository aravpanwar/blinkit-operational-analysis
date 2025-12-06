#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("Context-Aware Supply Chain Analysis...")

# Setup
output_dir = 'outputs/'
os.makedirs(output_dir, exist_ok=True)

# Load data
products = pd.read_csv('data/blinkit_products.csv')
orders = pd.read_csv('data/blinkit_orders.csv')
order_items = pd.read_csv('data/blinkit_order_items.csv')
delivery = pd.read_csv('data/blinkit_delivery_performance.csv')
inventory = pd.read_csv('data/blinkit_inventory.csv')

# Determine dataset context
total_inventory_records = len(inventory)
records_with_damage = len(inventory[inventory['damaged_stock'] > 0])
damage_ratio = records_with_damage / total_inventory_records

if damage_ratio > 0.3:  # If more than 30% of records show damage
    dataset_context = "OPERATIONAL_ISSUES_FOCUS"
    print("CONTEXT: Dataset appears focused on operational issues/returns")
else:
    dataset_context = "GENERAL_OPERATIONS" 
    print("CONTEXT: Dataset appears to represent general operations")

# ABC Analysis (always relevant)
supply_chain_data = pd.merge(order_items, products, on='product_id', how='left')
product_performance = supply_chain_data.groupby(['product_id', 'product_name']).agg({
    'unit_price': 'sum', 'quantity': 'sum'
}).reset_index()
product_performance = product_performance.rename(columns={'unit_price': 'total_revenue'})
product_performance = product_performance.sort_values('total_revenue', ascending=False)
product_performance['cumulative_revenue_percent'] = (product_performance['total_revenue'].cumsum() / product_performance['total_revenue'].sum()) * 100

def scm_abc_classify(row):
    if row['cumulative_revenue_percent'] <= 80: return 'A-Critical'
    elif row['cumulative_revenue_percent'] <= 95: return 'B-Important'
    else: return 'C-Standard'

product_performance['inventory_priority'] = product_performance.apply(scm_abc_classify, axis=1)

# Delivery Performance
delivery_times = delivery['delivery_time_minutes']
avg_delivery_time = delivery_times.mean()
on_time_rate = len(delivery[delivery['delivery_time_minutes'] <= 30]) / len(delivery) * 100

# Context-aware inventory analysis
if dataset_context == "OPERATIONAL_ISSUES_FOCUS":
    print("Applying issues-focused analysis...")
    # Focus on problem identification and root cause analysis
    high_damage_products = inventory[inventory['damaged_stock'] > 0].groupby('product_id').agg({
        'stock_received': 'sum', 'damaged_stock': 'sum'
    }).reset_index()
    high_damage_products['damage_rate'] = (high_damage_products['damaged_stock'] / high_damage_products['stock_received']) * 100
    high_damage_products = high_damage_products[high_damage_products['damage_rate'] > 10]  # Focus on significant damage
    
    # Merge with product info
    high_damage_analysis = pd.merge(high_damage_products, products, on='product_id', how='left')
    
    avg_damage_rate = high_damage_analysis['damage_rate'].mean() if len(high_damage_analysis) > 0 else 0
    problem_products_count = len(high_damage_analysis)
    
else:
    print("Applying general operations analysis...")
    # Standard inventory analysis
    valid_inventory = inventory[inventory['stock_received'] > 0]
    total_received = valid_inventory['stock_received'].sum()
    total_damaged = valid_inventory['damaged_stock'].sum()
    avg_damage_rate = (total_damaged / total_received) * 100 if total_received > 0 else 0
    problem_products_count = len(inventory[inventory['damaged_stock'] > 0])

# Generate appropriate visualizations
plt.figure(figsize=(12, 6))
if dataset_context == "OPERATIONAL_ISSUES_FOCUS" and len(high_damage_analysis) > 0:
    # Focus on problem products
    top_problem_products = high_damage_analysis.nlargest(15, 'damage_rate')
    plt.barh(range(len(top_problem_products)), top_problem_products['damage_rate'], color='red', alpha=0.7)
    plt.yticks(range(len(top_problem_products)), [str(name)[:25] + '...' for name in top_problem_products['product_name']])
    plt.xlabel('Damage Rate (%)')
    plt.title('Top 15 Products with Highest Damage Rates\n(Operational Issues Focus)')
    plt.gca().invert_yaxis()
else:
    # General damage distribution
    valid_inventory = inventory[inventory['stock_received'] > 0]
    valid_inventory = valid_inventory[valid_inventory['damaged_stock'] <= valid_inventory['stock_received']]
    damage_rates = (valid_inventory['damaged_stock'] / valid_inventory['stock_received']) * 100
    damage_rates = damage_rates[damage_rates <= 100]  # Remove outliers
    
    plt.hist(damage_rates, bins=20, alpha=0.7, color='orange', edgecolor='black')
    plt.axvline(damage_rates.mean(), color='red', linestyle='--', label=f'Average: {damage_rates.mean():.1f}%')
    plt.xlabel('Damage Rate (%)')
    plt.ylabel('Number of Products')
    plt.title('Damage Rate Distribution\n(General Operations View)')
    plt.legend()

plt.tight_layout()
plt.savefig(f'{output_dir}scm_context_aware_analysis.png', dpi=300, bbox_inches='tight')
plt.close()

# Executive Summary
print("\n" + "="*70)
print("CONTEXT-AWARE SUPPLY CHAIN ANALYSIS")
print("="*70)

print(f"\nDATASET CONTEXT: {dataset_context}")
print(f"Total analysis records: {len(inventory):,}")

print(f"\nINVENTORY PRIORITIZATION (ABC ANALYSIS):")
a_items = len(product_performance[product_performance['inventory_priority'] == 'A-Critical'])
print(f"  A-Critical items: {a_items} products (80% of revenue)")

print(f"\nLOGISTICS PERFORMANCE:")
print(f"  Average delivery time: {avg_delivery_time:.1f} minutes")
print(f"  On-time delivery rate: {on_time_rate:.1f}%")

print(f"\nINVENTORY HEALTH:")
print(f"  Products with damage issues: {problem_products_count}")
print(f"  Average damage rate: {avg_damage_rate:.1f}%")

if dataset_context == "OPERATIONAL_ISSUES_FOCUS":
    print(f"\nOPERATIONAL ISSUES FOCUS:")
    print(f"  Analysis focused on identifying root causes of inventory problems")
    print(f"  High damage rates indicate need for process improvement")
else:
    print(f"\nGENERAL OPERATIONS:")
    print(f"  Standard supply chain performance assessment")
    print(f"  Damage rates within expected range for operations")

print(f"\nRECOMMENDATIONS:")
if dataset_context == "OPERATIONAL_ISSUES_FOCUS":
    print("  1. Conduct root cause analysis for high-damage products")
    print("  2. Implement quality control measures in warehouse operations")
    print("  3. Review handling and storage procedures")
    print("  4. Establish damage reduction targets and monitoring")
else:
    print("  1. Optimize inventory levels for A-class products")
    print("  2. Maintain delivery performance standards")
    print("  3. Implement continuous improvement for damage reduction")
    print("  4. Focus on preventive measures rather than reactive fixes")

print("="*70)
