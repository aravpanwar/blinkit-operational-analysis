#!/usr/bin/env python3
import pandas as pd
import numpy as np

print("Debugging Damage Rate Calculation...")

# Load inventory data
inventory = pd.read_csv('data/blinkit_inventory.csv')
print(f"Inventory data shape: {inventory.shape}")
print(f"Inventory columns: {list(inventory.columns)}")

# Check the actual values
print("\nSample of inventory data:")
print(inventory.head(10))

print(f"\nTotal records: {len(inventory)}")
print(f"Unique products: {inventory['product_id'].nunique()}")

# Check stock received and damaged stock statistics
print(f"\nStock Received - Min: {inventory['stock_received'].min()}, Max: {inventory['stock_received'].max()}, Mean: {inventory['stock_received'].mean():.2f}")
print(f"Damaged Stock - Min: {inventory['damaged_stock'].min()}, Max: {inventory['damaged_stock'].max()}, Mean: {inventory['damaged_stock'].mean():.2f}")

# Check if damaged stock ever exceeds stock received
problematic = inventory[inventory['damaged_stock'] > inventory['stock_received']]
print(f"\nRecords where damaged > received: {len(problematic)}")

# Calculate damage rate properly
print(f"\nCalculating damage rate by product...")
product_damage = inventory.groupby('product_id').agg({
    'stock_received': 'sum',
    'damaged_stock': 'sum'
}).reset_index()

product_damage['damage_rate'] = (product_damage['damaged_stock'] / product_damage['stock_received']) * 100

print(f"Damage rate statistics:")
print(f"  Min: {product_damage['damage_rate'].min():.2f}%")
print(f"  Max: {product_damage['damage_rate'].max():.2f}%")
print(f"  Mean: {product_damage['damage_rate'].mean():.2f}%")
print(f"  Median: {product_damage['damage_rate'].median():.2f}%")

# Check products with extremely high damage rates
high_damage = product_damage[product_damage['damage_rate'] > 50]
print(f"\nProducts with >50% damage rate: {len(high_damage)}")

if len(high_damage) > 0:
    print("\nHigh damage products sample:")
    print(high_damage.head())
