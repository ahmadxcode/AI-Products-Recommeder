import pandas as pd
import numpy as np

# ---------------- Products ----------------
categories = ['Electronics','Fitness','Sports','Home Appliances','Home Decor','Accessories','Furniture']
product_names = {
    'Electronics': ['Smartphone 128GB','Laptop Pro 16"','Wireless Headphones','Smartwatch','Bluetooth Speaker'],
    'Fitness': ['Yoga Mat','Dumbbell Set','Treadmill','Fitness Tracker','Jump Rope'],
    'Sports': ['Football','Basketball','Tennis Racket','Running Shoes','Cricket Bat'],
    'Home Appliances': ['Microwave Oven','Air Purifier','Coffee Maker','Vacuum Cleaner','Blender'],
    'Home Decor': ['Wall Painting','Vase','Decorative Lamp','Cushion Set','Curtains'],
    'Accessories': ['Backpack','Sunglasses','Leather Wallet','Wristband','Handbag'],
    'Furniture': ['Dining Table','Office Chair','Sofa Set','Bed Frame','Bookshelf']
}

products_list = []
product_id = 1
for cat in categories:
    for name in product_names[cat]:
        price = round(np.random.uniform(20, 1000),2)
        rating = round(np.random.uniform(3.5,5.0),1)
        description = f"{name} - High quality {cat.lower()} product."
        products_list.append([product_id, name, cat, price, rating, description])
        product_id +=1

products_df = pd.DataFrame(products_list, columns=['product_id','name','category','price','rating','description'])
products_df.to_csv("products.csv", index=False)

# ---------------- User Ratings ----------------
user_ids = range(1,101)
ratings_list = []

for user in user_ids:
    rated_products = np.random.choice(products_df['product_id'], size=np.random.randint(5,20), replace=False)
    for pid in rated_products:
        rating = round(np.random.uniform(3,5),1)
        ratings_list.append([user, pid, rating])

ratings_df = pd.DataFrame(ratings_list, columns=['user_id','product_id','rating'])
ratings_df.to_csv("user_ratings.csv", index=False)

print("✅ CSV files generated successfully!")
