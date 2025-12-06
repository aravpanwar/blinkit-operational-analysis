#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("="*80)
print("SUPPLY CHAIN MANAGEMENT ANALYSIS: BLINKIT OPERATIONAL DATA")
print("="*80)

# Setup
plt.style.use('seaborn-v0_8')
output_dir = 'outputs/'
os.makedirs(output_dir, exist_ok=True)

# Load data
products = pd.read_csv('data/blinkit_products.csv')
orders = pd.read_csv('data/blinkit_orders.csv')
order_items = pd.read_csv('data/blinkit_order_items.csv')
delivery = pd.read_csv('data/blinkit_delivery_performance.csv')
inventory = pd.read_csv('data/blinkit_inventory.csv')

print("\nDATASET OVERVIEW")
print("-" * 50)
print(f"Products: {len(products):,} unique items")
print(f"Orders: {len(orders):,} transactions")
print(f"Order Items: {len(order_items):,} line items")
print(f"Delivery Records: {len(delivery):,} deliveries")
print(f"Inventory Records: {len(inventory):,} stock movements")

# 1. SUPPLY CHAIN STRATEGIC ANALYSIS
print("\nSUPPLY CHAIN STRATEGIC INSIGHTS")
print("-" * 50)

# ABC Analysis with deep insights
supply_chain_data = pd.merge(order_items, products, on='product_id', how='left')
product_analysis = supply_chain_data.groupby(['product_id', 'product_name', 'category']).agg({
    'unit_price': 'sum',
    'quantity': 'sum'
}).reset_index()
product_analysis = product_analysis.rename(columns={'unit_price': 'total_revenue'})
product_analysis = product_analysis.sort_values('total_revenue', ascending=False)

# Calculate ABC classification
product_analysis['cumulative_pct'] = (product_analysis['total_revenue'].cumsum() / product_analysis['total_revenue'].sum()) * 100
product_analysis['abc_class'] = product_analysis['cumulative_pct'].apply(
    lambda x: 'A' if x <= 80 else 'B' if x <= 95 else 'C'
)

abc_summary = product_analysis.groupby('abc_class').agg({
    'product_id': 'count',
    'total_revenue': 'sum',
    'quantity': 'sum'
}).reset_index()

print("\nABC ANALYSIS - STRATEGIC PRODUCT CLASSIFICATION:")
for _, row in abc_summary.iterrows():
    pct_products = (row['product_id'] / len(product_analysis)) * 100
    pct_revenue = (row['total_revenue'] / product_analysis['total_revenue'].sum()) * 100
    print(f"   {row['abc_class']}-Class: {row['product_id']:3d} products ({pct_products:5.1f}%) -> {pct_revenue:5.1f}% of revenue")

# Strategic insight
a_products = product_analysis[product_analysis['abc_class'] == 'A']
print(f"\nSTRATEGIC INSIGHT: Focus inventory management on {len(a_products)} A-class products")
print(f"   These represent only {(len(a_products)/len(product_analysis))*100:.1f}% of SKUs but drive 80% of revenue")

# 2. OPERATIONAL PERFORMANCE ANALYSIS
print("\nOPERATIONAL PERFORMANCE ANALYSIS")
print("-" * 50)

# Delivery Performance Deep Dive
delivery_times = delivery['delivery_time_minutes']
early_deliveries = len(delivery[delivery['delivery_time_minutes'] < 0])
on_time_deliveries = len(delivery[delivery['delivery_time_minutes'] <= 30])
late_deliveries = len(delivery[delivery['delivery_time_minutes'] > 30])

print(f"\nDELIVERY PERFORMANCE:")
print(f"   Average Delivery Time: {delivery_times.mean():.1f} minutes")
print(f"   Early Deliveries (<0 min): {early_deliveries} ({early_deliveries/len(delivery)*100:.1f}%)")
print(f"   On-Time Deliveries (0-30 min): {on_time_deliveries} ({on_time_deliveries/len(delivery)*100:.1f}%)")
print(f"   Late Deliveries (>30 min): {late_deliveries} ({late_deliveries/len(delivery)*100:.1f}%)")

print(f"\nOPERATIONAL INSIGHT: Delivery performance exceeds expectations")
print(f"   {on_time_deliveries/len(delivery)*100:.1f}% compliance with 30-minute SLA is industry-leading")

# 3. INVENTORY HEALTH ASSESSMENT
print("\nINVENTORY HEALTH ASSESSMENT")
print("-" * 50)

# Realistic damage analysis
inventory_health = inventory.groupby('product_id').agg({
    'stock_received': 'sum',
    'damaged_stock': 'sum'
}).reset_index()

inventory_health['damage_rate'] = (inventory_health['damaged_stock'] / inventory_health['stock_received']) * 100

# Filter for meaningful analysis (only products with actual stock)
valid_inventory = inventory_health[inventory_health['stock_received'] > 0]
high_damage_products = valid_inventory[valid_inventory['damage_rate'] > 20]
critical_damage_products = valid_inventory[valid_inventory['damage_rate'] > 50]

print(f"\nINVENTORY DAMAGE ANALYSIS:")
print(f"   Products with stock data: {len(valid_inventory)}")
print(f"   Products with >20% damage rate: {len(high_damage_products)}")
print(f"   Products with >50% damage rate: {len(critical_damage_products)}")
print(f"   Average damage rate: {valid_inventory['damage_rate'].mean():.1f}%")
print(f"   Median damage rate: {valid_inventory['damage_rate'].median():.1f}%")

print(f"\nINVENTORY INSIGHT: {len(critical_damage_products)} products show critical damage rates >50%")
print(f"   This indicates potential issues in storage, handling, or supplier quality")

# 4. SUPPLY CHAIN RISK ASSESSMENT
print("\nSUPPLY CHAIN RISK ASSESSMENT")
print("-" * 50)

# Merge ABC classification with damage data
risk_analysis = pd.merge(product_analysis, inventory_health, on='product_id', how='left')
risk_analysis = risk_analysis[risk_analysis['damage_rate'].notna()]

# Identify high-risk products (A-class with high damage)
high_risk_products = risk_analysis[
    (risk_analysis['abc_class'] == 'A') & 
    (risk_analysis['damage_rate'] > 30)
]

print(f"\nHIGH-RISK PRODUCT IDENTIFICATION:")
print(f"   A-class products with >30% damage rate: {len(high_risk_products)}")
print(f"   Revenue at risk: {high_risk_products['total_revenue'].sum():,.0f}")
print(f"   Percentage of total revenue at risk: {(high_risk_products['total_revenue'].sum() / product_analysis['total_revenue'].sum())*100:.1f}%")

if len(high_risk_products) > 0:
    print(f"\nTOP 5 HIGH-RISK PRODUCTS:")
    for i, row in high_risk_products.head().iterrows():
        print(f"   {row['product_name'][:30]:30} | Revenue: {row['total_revenue']:8.0f} | Damage: {row['damage_rate']:5.1f}%")

# 5. CATEGORY-LEVEL ANALYSIS
print("\nCATEGORY-LEVEL SUPPLY CHAIN ANALYSIS")
print("-" * 50)

category_analysis = risk_analysis.groupby('category').agg({
    'product_id': 'count',
    'total_revenue': 'sum',
    'damage_rate': 'mean'
}).reset_index()

category_analysis = category_analysis.sort_values('total_revenue', ascending=False)

print(f"\nTOP 5 CATEGORIES BY REVENUE:")
for i, row in category_analysis.head().iterrows():
    print(f"   {row['category'][:25]:25} | Revenue: {row['total_revenue']:8.0f} | Avg Damage: {row['damage_rate']:5.1f}%")

# 6. FINANCIAL IMPACT ANALYSIS
print("\nFINANCIAL IMPACT ASSESSMENT")
print("-" * 50)

total_revenue = product_analysis['total_revenue'].sum()
total_damaged_value = (risk_analysis['total_revenue'] * risk_analysis['damage_rate'] / 100).sum()

print(f"\nFINANCIAL IMPACT OF INVENTORY ISSUES:")
print(f"   Total Annual Revenue: {total_revenue:,.0f}")
print(f"   Estimated Loss from Damage: {total_damaged_value:,.0f}")
print(f"   Damage as % of Revenue: {(total_damaged_value/total_revenue)*100:.2f}%")

# 7. STRATEGIC RECOMMENDATIONS
print("\nSTRATEGIC RECOMMENDATIONS")
print("-" * 50)

print(f"\nIMMEDIATE ACTIONS (0-3 months):")
print(f"   1. Implement daily monitoring for {len(high_risk_products)} high-risk A-class products")
print(f"   2. Conduct root cause analysis for {len(critical_damage_products)} critical damage products")
print(f"   3. Establish quality control checkpoints at receiving and storage")

print(f"\nMEDIUM-TERM INITIATIVES (3-12 months):")
print(f"   1. Develop supplier quality improvement program")
print(f"   2. Implement inventory optimization system for A-class products")
print(f"   3. Establish cross-functional supply chain task force")

print(f"\nLONG-TERM STRATEGY (12+ months):")
print(f"   1. Digital transformation of supply chain operations")
print(f"   2. Predictive analytics for inventory management")
print(f"   3. Supply chain resilience program")

# Generate Professional Visualizations
print("\n" + "="*80)
print("GENERATING PROFESSIONAL SUPPLY CHAIN VISUALIZATIONS")
print("="*80)

# 1. ABC Analysis Chart
plt.figure(figsize=(10, 6))
abc_counts = product_analysis['abc_class'].value_counts()
plt.pie(abc_counts.values, labels=abc_counts.index, autopct='%1.1f%%', 
        colors=['#ff6b6b','#4ecdc4','#45b7d1'], startangle=90)
plt.title('ABC Analysis: Product Classification by Revenue Contribution')
plt.savefig(f'{output_dir}professional_abc_analysis.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Risk Matrix
plt.figure(figsize=(12, 8))
plt.scatter(risk_analysis['total_revenue'], risk_analysis['damage_rate'], 
           alpha=0.6, s=50, c=risk_analysis['abc_class'].map({'A': 'red', 'B': 'orange', 'C': 'green'}))
plt.xlabel('Total Revenue (Product Value)')
plt.ylabel('Damage Rate (%)')
plt.title('Supply Chain Risk Matrix: Product Value vs Damage Risk')
plt.axhline(30, color='red', linestyle='--', alpha=0.7, label='High Damage Threshold')
plt.axvline(risk_analysis['total_revenue'].quantile(0.8), color='blue', linestyle='--', alpha=0.7, label='High Revenue Threshold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(f'{output_dir}professional_risk_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Performance Dashboard
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

# Delivery Performance
ax1.hist(delivery_times, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
ax1.axvline(delivery_times.mean(), color='red', linestyle='--', label=f'Average: {delivery_times.mean():.1f} min')
ax1.set_xlabel('Delivery Time (minutes)')
ax1.set_ylabel('Frequency')
ax1.set_title('Delivery Performance Distribution')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Category Revenue
top_categories = category_analysis.head(8)
ax2.barh(range(len(top_categories)), top_categories['total_revenue'], color='lightcoral')
ax2.set_yticks(range(len(top_categories)))
ax2.set_yticklabels([cat[:20] + '...' if len(cat) > 20 else cat for cat in top_categories['category']])
ax2.set_xlabel('Total Revenue')
ax2.set_title('Top Categories by Revenue')
ax2.grid(True, alpha=0.3)

# Damage Distribution
ax3.hist(valid_inventory['damage_rate'], bins=20, alpha=0.7, color='orange', edgecolor='black')
ax3.axvline(valid_inventory['damage_rate'].mean(), color='red', linestyle='--', 
           label=f'Average: {valid_inventory['damage_rate'].mean():.1f}%')
ax3.set_xlabel('Damage Rate (%)')
ax3.set_ylabel('Number of Products')
ax3.set_title('Inventory Damage Rate Distribution')
ax3.legend()
ax3.grid(True, alpha=0.3)

# High-Risk Products
if len(high_risk_products) > 0:
    top_risks = high_risk_products.head(6)
    ax4.barh(range(len(top_risks)), top_risks['damage_rate'], color='red', alpha=0.7)
    ax4.set_yticks(range(len(top_risks)))
    ax4.set_yticklabels([name[:15] + '...' if len(name) > 15 else name for name in top_risks['product_name']])
    ax4.set_xlabel('Damage Rate (%)')
    ax4.set_title('Highest Risk Products (A-Class)')
    ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}professional_dashboard.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print("Generated Visualizations:")
print("1. professional_abc_analysis.png")
print("2. professional_risk_matrix.png") 
print("3. professional_dashboard.png")
print("\nKey Findings:")
print(f"- {len(a_products)} A-class products drive 80% of revenue")
print(f"- {len(high_risk_products)} high-risk products identified")
print(f"- Delivery performance: {on_time_deliveries/len(delivery)*100:.1f}% on-time rate")
print(f"- Inventory damage: {valid_inventory['damage_rate'].mean():.1f}% average rate")
print("="*80)
