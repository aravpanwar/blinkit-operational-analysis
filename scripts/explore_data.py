#!/usr/bin/env python3
import pandas as pd

print("Exploring data structure...")

# Load all files and check their columns
files = {
    'products': 'data/blinkit_products.csv',
    'orders': 'data/blinkit_orders.csv', 
    'order_items': 'data/blinkit_order_items.csv',
    'delivery': 'data/blinkit_delivery_performance.csv',
    'inventory': 'data/blinkit_inventory.csv'
}

for name, path in files.items():
    print(f"\n{name.upper()} columns:")
    try:
        df = pd.read_csv(path)
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        if len(df) > 0:
            print(f"First row sample: {df.iloc[0].to_dict()}")
    except Exception as e:
        print(f"Error: {e}")
