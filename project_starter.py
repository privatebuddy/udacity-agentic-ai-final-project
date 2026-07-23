import pandas as pd
import numpy as np
import os
import time
import dotenv
import ast
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Union
from sqlalchemy import create_engine, Engine

# Create an SQLite database
db_engine = create_engine("sqlite:///munder_difflin.db")

# List containing the different kinds of papers 
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {"item_name": "A4 paper",                         "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",              "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                   "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",               "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                     "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                     "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                      "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",               "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                   "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                    "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                 "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                 "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                 "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                      "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                      "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                   "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",              "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",             "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                  "category": "paper",        "unit_price": 0.15},

    # Product Types (priced per unit)
    {"item_name": "Paper plates",                     "category": "product",      "unit_price": 0.10},  # per plate
    {"item_name": "Paper cups",                       "category": "product",      "unit_price": 0.08},  # per cup
    {"item_name": "Paper napkins",                    "category": "product",      "unit_price": 0.02},  # per napkin
    {"item_name": "Disposable cups",                  "category": "product",      "unit_price": 0.10},  # per cup
    {"item_name": "Table covers",                     "category": "product",      "unit_price": 1.50},  # per cover
    {"item_name": "Envelopes",                        "category": "product",      "unit_price": 0.05},  # per envelope
    {"item_name": "Sticky notes",                     "category": "product",      "unit_price": 0.03},  # per sheet
    {"item_name": "Notepads",                         "category": "product",      "unit_price": 2.00},  # per pad
    {"item_name": "Invitation cards",                 "category": "product",      "unit_price": 0.50},  # per card
    {"item_name": "Flyers",                           "category": "product",      "unit_price": 0.15},  # per flyer
    {"item_name": "Party streamers",                  "category": "product",      "unit_price": 0.05},  # per roll
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product", "unit_price": 0.20},  # per roll
    {"item_name": "Paper party bags",                 "category": "product",      "unit_price": 0.25},  # per bag
    {"item_name": "Name tags with lanyards",          "category": "product",      "unit_price": 0.75},  # per tag
    {"item_name": "Presentation folders",             "category": "product",      "unit_price": 0.50},  # per folder

    # Large-format items (priced per unit)
    {"item_name": "Large poster paper (24x36 inches)", "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},

    # Specialty papers
    {"item_name": "100 lb cover stock",               "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                 "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",             "category": "specialty",    "unit_price": 0.35},
]

# Given below are some utility functions you can use to implement your multi-agent system

def generate_sample_inventory(paper_supplies: list, coverage: float = 0.4, seed: int = 137) -> pd.DataFrame:
    """
    Generate inventory for exactly a specified percentage of items from the full paper supply list.

    This function randomly selects exactly `coverage` × N items from the `paper_supplies` list,
    and assigns each selected item:
    - a random stock quantity between 200 and 800,
    - a minimum stock level between 50 and 150.

    The random seed ensures reproducibility of selection and stock levels.

    Args:
        paper_supplies (list): A list of dictionaries, each representing a paper item with
                               keys 'item_name', 'category', and 'unit_price'.
        coverage (float, optional): Fraction of items to include in the inventory (default is 0.4, or 40%).
        seed (int, optional): Random seed for reproducibility (default is 137).

    Returns:
        pd.DataFrame: A DataFrame with the selected items and assigned inventory values, including:
                      - item_name
                      - category
                      - unit_price
                      - current_stock
                      - min_stock_level
    """
    # Ensure reproducible random output
    np.random.seed(seed)

    # Calculate number of items to include based on coverage
    num_items = int(len(paper_supplies) * coverage)

    # Randomly select item indices without replacement
    selected_indices = np.random.choice(
        range(len(paper_supplies)),
        size=num_items,
        replace=False
    )

    # Extract selected items from paper_supplies list
    selected_items = [paper_supplies[i] for i in selected_indices]

    # Construct inventory records
    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": np.random.randint(200, 800),  # Realistic stock range
            "min_stock_level": np.random.randint(50, 150)  # Reasonable threshold for reordering
        })

    # Return inventory as a pandas DataFrame
    return pd.DataFrame(inventory)

def init_database(db_engine: Engine, seed: int = 137) -> Engine:    
    """
    Set up the Munder Difflin database with all required tables and initial records.

    This function performs the following tasks:
    - Creates the 'transactions' table for logging stock orders and sales
    - Loads customer inquiries from 'quote_requests.csv' into a 'quote_requests' table
    - Loads previous quotes from 'quotes.csv' into a 'quotes' table, extracting useful metadata
    - Generates a random subset of paper inventory using `generate_sample_inventory`
    - Inserts initial financial records including available cash and starting stock levels

    Args:
        db_engine (Engine): A SQLAlchemy engine connected to the SQLite database.
        seed (int, optional): A random seed used to control reproducibility of inventory stock levels.
                              Default is 137.

    Returns:
        Engine: The same SQLAlchemy engine, after initializing all necessary tables and records.

    Raises:
        Exception: If an error occurs during setup, the exception is printed and raised.
    """
    try:
        # ----------------------------
        # 1. Create an empty 'transactions' table schema
        # ----------------------------
        transactions_schema = pd.DataFrame({
            "id": [],
            "item_name": [],
            "transaction_type": [],  # 'stock_orders' or 'sales'
            "units": [],             # Quantity involved
            "price": [],             # Total price for the transaction
            "transaction_date": [],  # ISO-formatted date
        })
        transactions_schema.to_sql("transactions", db_engine, if_exists="replace", index=False)

        # Set a consistent starting date
        initial_date = datetime(2025, 1, 1).isoformat()

        # ----------------------------
        # 2. Load and initialize 'quote_requests' table
        # ----------------------------
        quote_requests_df = pd.read_csv("quote_requests.csv")
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 3. Load and transform 'quotes' table
        # ----------------------------
        quotes_df = pd.read_csv("quotes.csv")
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date

        # Unpack metadata fields (job_type, order_size, event_type) if present
        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df["job_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))

        # Retain only relevant columns
        quotes_df = quotes_df[[
            "request_id",
            "total_amount",
            "quote_explanation",
            "order_date",
            "job_type",
            "order_size",
            "event_type"
        ]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 4. Generate inventory and seed stock
        # ----------------------------
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)

        # Seed initial transactions
        initial_transactions = []

        # Add a starting cash balance via a dummy sales transaction
        initial_transactions.append({
            "item_name": None,
            "transaction_type": "sales",
            "units": None,
            "price": 50000.0,
            "transaction_date": initial_date,
        })

        # Add one stock order transaction per inventory item
        for _, item in inventory_df.iterrows():
            initial_transactions.append({
                "item_name": item["item_name"],
                "transaction_type": "stock_orders",
                "units": item["current_stock"],
                "price": item["current_stock"] * item["unit_price"],
                "transaction_date": initial_date,
            })

        # Commit transactions to database
        pd.DataFrame(initial_transactions).to_sql("transactions", db_engine, if_exists="append", index=False)

        # Save the inventory reference table
        inventory_df.to_sql("inventory", db_engine, if_exists="replace", index=False)

        return db_engine

    except Exception as e:
        print(f"Error initializing database: {e}")
        raise

def create_transaction(
    item_name: str,
    transaction_type: str,
    quantity: int,
    price: float,
    date: Union[str, datetime],
) -> int:
    """
    This function records a transaction of type 'stock_orders' or 'sales' with a specified
    item name, quantity, total price, and transaction date into the 'transactions' table of the database.

    Args:
        item_name (str): The name of the item involved in the transaction.
        transaction_type (str): Either 'stock_orders' or 'sales'.
        quantity (int): Number of units involved in the transaction.
        price (float): Total price of the transaction.
        date (str or datetime): Date of the transaction in ISO 8601 format.

    Returns:
        int: The ID of the newly inserted transaction.

    Raises:
        ValueError: If `transaction_type` is not 'stock_orders' or 'sales'.
        Exception: For other database or execution errors.
    """
    try:
        # Convert datetime to ISO string if necessary
        date_str = date.isoformat() if isinstance(date, datetime) else date

        # Validate transaction type
        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")

        # Prepare transaction record as a single-row DataFrame
        transaction = pd.DataFrame([{
            "item_name": item_name,
            "transaction_type": transaction_type,
            "units": quantity,
            "price": price,
            "transaction_date": date_str,
        }])

        # Insert the record into the database
        transaction.to_sql("transactions", db_engine, if_exists="append", index=False)

        # Fetch and return the ID of the inserted row
        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])

    except Exception as e:
        print(f"Error creating transaction: {e}")
        raise

def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """
    Retrieve a snapshot of available inventory as of a specific date.

    This function calculates the net quantity of each item by summing 
    all stock orders and subtracting all sales up to and including the given date.

    Only items with positive stock are included in the result.

    Args:
        as_of_date (str): ISO-formatted date string (YYYY-MM-DD) representing the inventory cutoff.

    Returns:
        Dict[str, int]: A dictionary mapping item names to their current stock levels.
    """
    # SQL query to compute stock levels per item as of the given date
    query = """
        SELECT
            item_name,
            SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END) as stock
        FROM transactions
        WHERE item_name IS NOT NULL
        AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """

    # Execute the query with the date parameter
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})

    # Convert the result into a dictionary {item_name: stock}
    return dict(zip(result["item_name"], result["stock"]))

def get_stock_level(item_name: str, as_of_date: Union[str, datetime]) -> pd.DataFrame:
    """
    Retrieve the stock level of a specific item as of a given date.

    This function calculates the net stock by summing all 'stock_orders' and 
    subtracting all 'sales' transactions for the specified item up to the given date.

    Args:
        item_name (str): The name of the item to look up.
        as_of_date (str or datetime): The cutoff date (inclusive) for calculating stock.

    Returns:
        pd.DataFrame: A single-row DataFrame with columns 'item_name' and 'current_stock'.
    """
    # Convert date to ISO string format if it's a datetime object
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # SQL query to compute net stock level for the item
    stock_query = """
        SELECT
            item_name,
            COALESCE(SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END), 0) AS current_stock
        FROM transactions
        WHERE item_name = :item_name
        AND transaction_date <= :as_of_date
    """

    # Execute query and return result as a DataFrame
    return pd.read_sql(
        stock_query,
        db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )

def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on the requested order quantity and a starting date.

    Delivery lead time increases with order size:
        - ≤10 units: same day
        - 11–100 units: 1 day
        - 101–1000 units: 4 days
        - >1000 units: 7 days

    Args:
        input_date_str (str): The starting date in ISO format (YYYY-MM-DD).
        quantity (int): The number of units in the order.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    # Debug log (comment out in production if needed)
    print(f"FUNC (get_supplier_delivery_date): Calculating for qty {quantity} from date string '{input_date_str}'")

    # Attempt to parse the input date
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        # Fallback to current date on format error
        print(f"WARN (get_supplier_delivery_date): Invalid date format '{input_date_str}', using today as base.")
        input_date_dt = datetime.now()

    # Determine delivery delay based on quantity
    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    # Add delivery days to the starting date
    delivery_date_dt = input_date_dt + timedelta(days=days)

    # Return formatted delivery date
    return delivery_date_dt.strftime("%Y-%m-%d")

def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    """
    Calculate the current cash balance as of a specified date.

    The balance is computed by subtracting total stock purchase costs ('stock_orders')
    from total revenue ('sales') recorded in the transactions table up to the given date.

    Args:
        as_of_date (str or datetime): The cutoff date (inclusive) in ISO format or as a datetime object.

    Returns:
        float: Net cash balance as of the given date. Returns 0.0 if no transactions exist or an error occurs.
    """
    try:
        # Convert date to ISO format if it's a datetime object
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        # Query all transactions on or before the specified date
        transactions = pd.read_sql(
            "SELECT * FROM transactions WHERE transaction_date <= :as_of_date",
            db_engine,
            params={"as_of_date": as_of_date},
        )

        # Compute the difference between sales and stock purchases
        if not transactions.empty:
            total_sales = transactions.loc[transactions["transaction_type"] == "sales", "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)

        return 0.0

    except Exception as e:
        print(f"Error getting cash balance: {e}")
        return 0.0

def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    """
    Generate a complete financial report for the company as of a specific date.

    This includes:
    - Cash balance
    - Inventory valuation
    - Combined asset total
    - Itemized inventory breakdown
    - Top 5 best-selling products

    Args:
        as_of_date (str or datetime): The date (inclusive) for which to generate the report.

    Returns:
        Dict: A dictionary containing the financial report fields:
            - 'as_of_date': The date of the report
            - 'cash_balance': Total cash available
            - 'inventory_value': Total value of inventory
            - 'total_assets': Combined cash and inventory value
            - 'inventory_summary': List of items with stock and valuation details
            - 'top_selling_products': List of top 5 products by revenue
    """
    # Normalize date input
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # Get current cash balance
    cash = get_cash_balance(as_of_date)

    # Get current inventory snapshot
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)
    inventory_value = 0.0
    inventory_summary = []

    # Compute total inventory value and summary by item
    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value

        inventory_summary.append({
            "item_name": item["item_name"],
            "stock": stock,
            "unit_price": item["unit_price"],
            "value": item_value,
        })

    # Identify top-selling products by revenue
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price) as total_revenue
        FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={"date": as_of_date})
    top_selling_products = top_sales.to_dict(orient="records")

    return {
        "as_of_date": as_of_date,
        "cash_balance": cash,
        "inventory_value": inventory_value,
        "total_assets": cash + inventory_value,
        "inventory_summary": inventory_summary,
        "top_selling_products": top_selling_products,
    }


def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """
    Retrieve a list of historical quotes that match any of the provided search terms.

    The function searches both the original customer request (from `quote_requests`) and
    the explanation for the quote (from `quotes`) for each keyword. Results are sorted by
    most recent order date and limited by the `limit` parameter.

    Args:
        search_terms (List[str]): List of terms to match against customer requests and explanations.
        limit (int, optional): Maximum number of quote records to return. Default is 5.

    Returns:
        List[Dict]: A list of matching quotes, each represented as a dictionary with fields:
            - original_request
            - total_amount
            - quote_explanation
            - job_type
            - order_size
            - event_type
            - order_date
    """
    conditions = []
    params = {}

    # Build SQL WHERE clause using LIKE filters for each search term
    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(
            f"(LOWER(qr.response) LIKE :{param_name} OR "
            f"LOWER(q.quote_explanation) LIKE :{param_name})"
        )
        params[param_name] = f"%{term.lower()}%"

    # Combine conditions; fallback to always-true if no terms provided
    where_clause = " AND ".join(conditions) if conditions else "1=1"

    # Final SQL query to join quotes with quote_requests
    query = f"""
        SELECT
            qr.response AS original_request,
            q.total_amount,
            q.quote_explanation,
            q.job_type,
            q.order_size,
            q.event_type,
            q.order_date
        FROM quotes q
        JOIN quote_requests qr ON q.request_id = qr.id
        WHERE {where_clause}
        ORDER BY q.order_date DESC
        LIMIT {limit}
    """

    # Execute parameterized query
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

########################
########################
########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################


# =============================================================================
# Multi-Agent System for the Munder Difflin / Beaver's Choice Paper Company
# -----------------------------------------------------------------------------
# Framework: smolagents (OpenAI-compatible model via the Udacity/Vocareum proxy).
#
# Architecture (4 agents, max 5 allowed):
#   * Orchestrator Agent (CodeAgent) - parses the customer request, delegates to
#     the three worker agents in sequence, and composes the customer-facing reply.
#   * Inventory Agent   - checks stock and reorders from the supplier when short.
#   * Quoting Agent     - builds itemized quotes with bulk discounts using history.
#   * Sales Agent       - verifies delivery feasibility and finalizes the sale.
#
# Every helper function from the starter code is used by at least one tool:
#   create_transaction, get_all_inventory, get_stock_level,
#   get_supplier_delivery_date, get_cash_balance, generate_financial_report,
#   search_quote_history.
# =============================================================================

import re
import json
from smolagents import ToolCallingAgent, CodeAgent, tool, OpenAIServerModel

# -----------------------------------------------------------------------------
# Environment & model setup
# -----------------------------------------------------------------------------
dotenv.load_dotenv()

# The project uses an OpenAI-compatible proxy hosted by Udacity/Vocareum.
MODEL_ID = os.getenv("MODEL_ID", "gpt-4o-mini")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://openai.vocareum.com/v1")
OPENAI_API_KEY = os.getenv("UDACITY_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")


def build_model() -> OpenAIServerModel:
    """Instantiate the shared LLM used by every agent.

    Constructed lazily (only when the agents are built) so that the module can be
    imported and its tools unit-tested even when no API key is configured.
    """
    return OpenAIServerModel(
        model_id=MODEL_ID,
        api_base=OPENAI_API_BASE,
        api_key=OPENAI_API_KEY,
    )


# -----------------------------------------------------------------------------
# Business configuration
# -----------------------------------------------------------------------------
# Catalog prices are the *sale* prices charged to customers (they match the
# historical quotes in quotes.csv). We assume the company buys restock from its
# supplier at a wholesale fraction of the sale price so that the business stays
# profitable; this only affects the cost recorded for reorder transactions.
CATALOG_UNIT_PRICES = {item["item_name"]: item["unit_price"] for item in paper_supplies}
CATALOG_ITEMS = list(CATALOG_UNIT_PRICES.keys())
SUPPLIER_COST_RATE = 0.5  # reorder cost = 50% of the catalog sale price

# Bulk-discount tiers based on the total number of units in an order.
# Checked from largest threshold to smallest; the first match wins.
BULK_DISCOUNT_TIERS = [
    (5000, 0.15),
    (1000, 0.10),
    (500, 0.05),
    (0, 0.0),
]

# Ordered normalization rules mapping loose customer phrasing to the exact
# inventory item name. Specific paper *types* are listed before generic size
# tokens so that, e.g., "A4 glossy paper" resolves to "Glossy paper" rather than
# plain "A4 paper". A phrase that matches no rule is treated as an item we do not
# carry (e.g. balloons, tickets, A3/A5 sizes, cardboard) and is declined.
_NORMALIZATION_RULES = [
    # Specialty papers (most specific first)
    (["cover stock"], "100 lb cover stock"),
    (["text paper"], "80 lb text paper"),
    (["gsm cardstock"], "250 gsm cardstock"),
    (["gsm poster"], "220 gsm poster paper"),
    # Paper types
    (["glossy"], "Glossy paper"),
    (["matte"], "Matte paper"),
    (["construction"], "Construction paper"),
    (["cardstock"], "Cardstock"),
    (["card stock"], "Cardstock"),
    (["bright"], "Bright-colored paper"),
    (["colored"], "Colored paper"),
    (["colorful"], "Colored paper"),
    (["recycled"], "Recycled paper"),
    (["eco"], "Eco-friendly paper"),
    (["kraft"], "Kraft paper"),
    (["heavyweight"], "Heavyweight paper"),
    (["large poster"], "Large poster paper (24x36 inches)"),
    (["poster"], "Poster paper"),
    (["banner", "roll"], "Rolls of banner paper (36-inch width)"),
    (["banner"], "Banner paper"),
    (["photo"], "Photo paper"),
    (["glitter"], "Glitter paper"),
    (["patterned"], "Patterned paper"),
    (["decorative", "tape"], "Decorative adhesive tape (washi tape)"),
    (["washi"], "Decorative adhesive tape (washi tape)"),
    (["decorative"], "Decorative paper"),
    (["letterhead"], "Letterhead paper"),
    (["legal"], "Legal-size paper"),
    (["crepe"], "Crepe paper"),
    (["butcher"], "Butcher paper"),
    (["wrapping"], "Wrapping paper"),
    (["uncoated"], "Uncoated paper"),
    # Products
    (["napkin"], "Paper napkins"),
    (["disposable cup"], "Disposable cups"),
    (["cup"], "Paper cups"),
    (["paper plate"], "Paper plates"),
    (["plate"], "Paper plates"),
    (["envelope"], "Envelopes"),
    (["streamer"], "Party streamers"),
    (["flyer"], "Flyers"),
    (["invitation"], "Invitation cards"),
    (["notepad"], "Notepads"),
    (["sticky"], "Sticky notes"),
    (["table cover"], "Table covers"),
    (["name tag"], "Name tags with lanyards"),
    (["lanyard"], "Name tags with lanyards"),
    (["presentation folder"], "Presentation folders"),
    (["folder"], "Presentation folders"),
    (["party bag"], "Paper party bags"),
    # Generic sizes / printer paper (checked last so specific types win)
    (["letter"], "Letter-sized paper"),
    (["standard copy"], "Standard copy paper"),
    (["copy paper"], "Standard copy paper"),
    (["a4"], "A4 paper"),
    (["printer paper"], "A4 paper"),
    (["printing paper"], "A4 paper"),
    (["print paper"], "A4 paper"),
]


def normalize_item_name(raw_name: str) -> Union[str, None]:
    """Resolve a free-text item description to an exact catalog item name.

    Args:
        raw_name (str): The item phrase as written by the customer, e.g.
                        "200 sheets of A4 glossy paper".

    Returns:
        str: The exact catalog item name if a rule matches, otherwise None
             (meaning the company does not carry the requested item).
    """
    if not raw_name:
        return None
    text_lc = raw_name.lower()
    # Exact catalog name already present.
    for item in CATALOG_ITEMS:
        if item.lower() in text_lc:
            return item
    # Keyword rules.
    for keywords, canonical in _NORMALIZATION_RULES:
        if all(kw in text_lc for kw in keywords):
            return canonical
    return None


def _bulk_discount_rate(total_units: int) -> float:
    """Return the bulk-discount rate for a given total unit count."""
    for threshold, rate in BULK_DISCOUNT_TIERS:
        if total_units >= threshold:
            return rate
    return 0.0


def _parse_items(items_json: str) -> List[Dict]:
    """Parse a JSON string of ``[{"item": name, "quantity": n}, ...]`` items.

    Accepts either a JSON list or a single JSON object and always returns a list.
    """
    data = json.loads(items_json)
    if isinstance(data, dict):
        data = [data]
    parsed = []
    for entry in data:
        parsed.append({
            "item": str(entry.get("item", "")).strip(),
            "quantity": int(entry.get("quantity", 0)),
        })
    return parsed


# =============================================================================
# Tools for the INVENTORY agent
# =============================================================================
@tool
def get_inventory_report(as_of_date: str) -> str:
    """Return a snapshot of all items currently in stock as of a date.

    Wraps the ``get_all_inventory`` helper. Use this for an overview / health
    check of what the warehouse holds before quoting large orders.

    Args:
        as_of_date: The cutoff date in ISO format (YYYY-MM-DD).

    Returns:
        A JSON string mapping each in-stock item name to its available units.
    """
    inventory = get_all_inventory(as_of_date)
    return json.dumps({k: int(v) for k, v in inventory.items()})


@tool
def check_stock(item_name: str, quantity: int, as_of_date: str) -> str:
    """Check whether a requested item and quantity can be met from current stock.

    Normalizes the item name to the exact catalog name, then wraps
    ``get_stock_level``.

    Args:
        item_name: Free-text or exact name of the requested item.
        quantity: Number of units requested.
        as_of_date: The cutoff date in ISO format (YYYY-MM-DD).

    Returns:
        A JSON string with keys: matched_item (exact name or null), carried
        (bool), current_stock, requested, sufficient (bool) and shortfall.
    """
    canonical = normalize_item_name(item_name)
    if canonical is None:
        return json.dumps({
            "matched_item": None,
            "carried": False,
            "requested": int(quantity),
            "sufficient": False,
            "reason": f"'{item_name}' is not a product we carry.",
        })
    stock_df = get_stock_level(canonical, as_of_date)
    current_stock = int(stock_df["current_stock"].iloc[0])
    shortfall = max(0, int(quantity) - current_stock)
    return json.dumps({
        "matched_item": canonical,
        "carried": True,
        "current_stock": current_stock,
        "requested": int(quantity),
        "sufficient": shortfall == 0,
        "shortfall": shortfall,
    })


@tool
def restock_item(item_name: str, quantity: int, as_of_date: str) -> str:
    """Order additional units of an item from the supplier to cover a shortfall.

    Confirms the item is carried, checks the company can afford the purchase with
    ``get_cash_balance``, estimates arrival with ``get_supplier_delivery_date``,
    and records the purchase with ``create_transaction`` (type 'stock_orders').

    Args:
        item_name: Free-text or exact name of the item to restock.
        quantity: Number of units to order from the supplier.
        as_of_date: The order date in ISO format (YYYY-MM-DD).

    Returns:
        A JSON string describing whether the restock succeeded, its cost, and the
        estimated supplier delivery date.
    """
    canonical = normalize_item_name(item_name)
    if canonical is None:
        return json.dumps({
            "restocked": False,
            "reason": f"'{item_name}' is not a product we carry, so it cannot be restocked.",
        })
    quantity = int(quantity)
    cost = round(quantity * CATALOG_UNIT_PRICES[canonical] * SUPPLIER_COST_RATE, 2)
    cash = get_cash_balance(as_of_date)
    if cost > cash:
        return json.dumps({
            "restocked": False,
            "matched_item": canonical,
            "reason": "Insufficient cash on hand to reorder this quantity from the supplier.",
        })
    delivery_date = get_supplier_delivery_date(as_of_date, quantity)
    create_transaction(canonical, "stock_orders", quantity, cost, as_of_date)
    return json.dumps({
        "restocked": True,
        "matched_item": canonical,
        "units_ordered": quantity,
        "supplier_delivery_date": delivery_date,
    })


# =============================================================================
# Tools for the QUOTING agent
# =============================================================================
@tool
def search_similar_quotes(search_terms: str) -> str:
    """Look up historical quotes similar to the current request for pricing guidance.

    Wraps the ``search_quote_history`` helper.

    Args:
        search_terms: Comma-separated keywords (e.g. "cardstock, ceremony, large").

    Returns:
        A JSON string with a list of past quotes (amount, explanation, job/event
        type). Returns an empty list if nothing comparable is found.
    """
    terms = [t.strip() for t in search_terms.split(",") if t.strip()]
    history = search_quote_history(terms, limit=5)
    trimmed = [
        {
            "total_amount": h.get("total_amount"),
            "job_type": h.get("job_type"),
            "order_size": h.get("order_size"),
            "event_type": h.get("event_type"),
            "quote_explanation": h.get("quote_explanation"),
        }
        for h in history
    ]
    return json.dumps(trimmed)


@tool
def calculate_quote(items_json: str, as_of_date: str) -> str:
    """Build an itemized price quote for a set of items, applying a bulk discount.

    For each item it normalizes the name, prices it at the catalog rate, and
    confirms availability with ``get_stock_level``. A tiered bulk discount is
    applied to the whole order based on the total unit count. This tool does NOT
    record any transaction; it only prices the order.

    Args:
        items_json: JSON list of objects like
                    [{"item": "A4 paper", "quantity": 200}, ...].
        as_of_date: The quote date in ISO format (YYYY-MM-DD).

    Returns:
        A JSON string with the itemized breakdown, subtotal, discount rate/amount,
        final total, and any unavailable items with reasons.
    """
    items = _parse_items(items_json)
    line_items = []
    unavailable = []
    total_units = 0
    subtotal = 0.0
    for entry in items:
        canonical = normalize_item_name(entry["item"])
        qty = entry["quantity"]
        if canonical is None:
            unavailable.append({"item": entry["item"], "reason": "not carried"})
            continue
        stock_df = get_stock_level(canonical, as_of_date)
        current_stock = int(stock_df["current_stock"].iloc[0])
        unit_price = CATALOG_UNIT_PRICES[canonical]
        line_total = round(qty * unit_price, 2)
        subtotal += line_total
        total_units += qty
        line_items.append({
            "item": canonical,
            "quantity": qty,
            "unit_price": unit_price,
            "line_total": line_total,
            "in_stock": current_stock,
            "needs_restock": qty > current_stock,
        })
    discount_rate = _bulk_discount_rate(total_units)
    discount_amount = round(subtotal * discount_rate, 2)
    total = round(subtotal - discount_amount, 2)
    return json.dumps({
        "line_items": line_items,
        "unavailable": unavailable,
        "subtotal": round(subtotal, 2),
        "discount_rate": discount_rate,
        "discount_amount": discount_amount,
        "total": total,
    })


# =============================================================================
# Tools for the SALES / ORDERING agent
# =============================================================================
@tool
def get_delivery_estimate(quantity: int, as_of_date: str) -> str:
    """Estimate when an order of a given size can be delivered.

    Wraps the ``get_supplier_delivery_date`` helper (larger orders take longer).

    Args:
        quantity: The number of units in the order.
        as_of_date: The order date in ISO format (YYYY-MM-DD).

    Returns:
        The estimated delivery date as an ISO string (YYYY-MM-DD).
    """
    return get_supplier_delivery_date(as_of_date, int(quantity))


@tool
def finalize_sale(items_json: str, as_of_date: str) -> str:
    """Finalize a sale: verify stock, record the sale, and report the new balance.

    Declines the whole order if any item is not carried or is short on stock (the
    inventory agent should restock first). On success it records one
    ``create_transaction`` (type 'sales') per line at the discounted price and
    reports the updated cash balance from ``get_cash_balance``.

    Args:
        items_json: JSON list like [{"item": "A4 paper", "quantity": 200}, ...].
        as_of_date: The transaction date in ISO format (YYYY-MM-DD).

    Returns:
        A JSON string with the fulfillment result: either a decline with reasons,
        or a success payload (itemized charges, discount, total, delivery date,
        and updated cash balance).
    """
    items = _parse_items(items_json)
    priced = []
    unavailable = []
    shortfalls = []
    total_units = 0
    subtotal = 0.0
    for entry in items:
        canonical = normalize_item_name(entry["item"])
        qty = entry["quantity"]
        if canonical is None:
            unavailable.append(entry["item"])
            continue
        stock_df = get_stock_level(canonical, as_of_date)
        current_stock = int(stock_df["current_stock"].iloc[0])
        if qty > current_stock:
            shortfalls.append({"item": canonical, "requested": qty, "in_stock": current_stock})
            continue
        unit_price = CATALOG_UNIT_PRICES[canonical]
        subtotal += qty * unit_price
        total_units += qty
        priced.append({"item": canonical, "quantity": qty, "unit_price": unit_price})

    if unavailable or shortfalls:
        return json.dumps({
            "fulfilled": False,
            "unavailable_items": unavailable,
            "insufficient_stock": shortfalls,
            "reason": "Order not finalized because some items are not carried or are out of stock.",
        })

    discount_rate = _bulk_discount_rate(total_units)
    charged_items = []
    grand_total = 0.0
    for line in priced:
        gross = line["quantity"] * line["unit_price"]
        net = round(gross * (1 - discount_rate), 2)
        grand_total += net
        create_transaction(line["item"], "sales", line["quantity"], net, as_of_date)
        charged_items.append({
            "item": line["item"],
            "quantity": line["quantity"],
            "unit_price": line["unit_price"],
            "amount_charged": net,
        })
    grand_total = round(grand_total, 2)
    delivery_date = get_supplier_delivery_date(as_of_date, total_units)
    new_balance = get_cash_balance(as_of_date)
    return json.dumps({
        "fulfilled": True,
        "items": charged_items,
        "discount_rate": discount_rate,
        "total_charged": grand_total,
        "delivery_date": delivery_date,
        "cash_balance": round(new_balance, 2),
    })


# =============================================================================
# Tool for the ORCHESTRATOR agent (internal health check)
# =============================================================================
@tool
def financial_health_check(as_of_date: str) -> str:
    """Report the company's cash, inventory value, and total assets.

    Wraps ``generate_financial_report`` (and ``get_cash_balance``) for an internal
    solvency check before committing to large orders. This is internal-only
    information and must not be shown verbatim to customers.

    Args:
        as_of_date: The report date in ISO format (YYYY-MM-DD).

    Returns:
        A JSON string with cash_balance, inventory_value and total_assets.
    """
    report = generate_financial_report(as_of_date)
    return json.dumps({
        "cash_balance": round(report["cash_balance"], 2),
        "inventory_value": round(report["inventory_value"], 2),
        "total_assets": round(report["total_assets"], 2),
    })


# -----------------------------------------------------------------------------
# Agents: three specialized workers coordinated by an orchestrator
# -----------------------------------------------------------------------------
ORCHESTRATOR_INSTRUCTIONS = """
You are the orchestrator for the Beaver's Choice Paper Company. For each customer
request you coordinate three specialist agents and then write the final reply to
the customer.

You are given a single customer message that ends with "(Date of request: DATE)".
Use that DATE (ISO format) as the as_of_date for every agent/tool call.

Follow this process:
1. Read the message and extract every distinct item with its requested quantity,
   and the customer's required delivery date if stated.
2. Ask `inventory_agent` to check stock for all requested items on the request
   date. For any carried item that is short on stock, have it restock the
   shortfall from the supplier when affordable and when the supplier delivery
   date meets the customer's deadline. Items that are not carried, or that cannot
   be restocked in time, cannot be fulfilled.
3. If NONE of the requested items can be fulfilled, politely decline the whole
   order, clearly stating why (e.g. items not carried, cannot deliver in time).
4. Otherwise ask `quoting_agent` for an itemized quote (with any bulk discount)
   for the fulfillable items, optionally consulting historical quotes.
5. Ask `sales_agent` to finalize the sale for the fulfillable items on the
   request date and to confirm the delivery date.
6. Write a clear, friendly, customer-facing reply that includes: the itemized
   quote, the bulk discount and why it was applied, the final total, the expected
   delivery date, and a clear explanation for any item you could NOT fulfill.

Rules:
- Always call tools/agents with exact item names returned by the inventory agent.
- Never reveal internal costs, profit margins, supplier wholesale rates, cash
  balances, or raw system/JSON output to the customer.
- The final answer must be the polished customer-facing message only.
"""


def build_orchestrator() -> CodeAgent:
    """Construct the worker agents and the orchestrator that manages them."""
    model = build_model()

    inventory_agent = ToolCallingAgent(
        tools=[get_inventory_report, check_stock, restock_item],
        model=model,
        name="inventory_agent",
        description=(
            "Checks whether requested paper items are carried and in stock, and "
            "restocks shortfalls from the supplier when affordable and timely. "
            "Provide item names, quantities, and the request date."
        ),
        max_steps=8,
    )

    quoting_agent = ToolCallingAgent(
        tools=[search_similar_quotes, calculate_quote],
        model=model,
        name="quoting_agent",
        description=(
            "Produces itemized price quotes with strategic bulk discounts, using "
            "historical quotes for guidance. Provide the list of items with "
            "quantities and the request date."
        ),
        max_steps=8,
    )

    sales_agent = ToolCallingAgent(
        tools=[get_delivery_estimate, finalize_sale],
        model=model,
        name="sales_agent",
        description=(
            "Finalizes a sale by verifying stock and delivery timelines and "
            "recording the transaction. Provide the confirmed items, quantities, "
            "and the request date."
        ),
        max_steps=8,
    )

    orchestrator = CodeAgent(
        tools=[financial_health_check],
        model=model,
        managed_agents=[inventory_agent, quoting_agent, sales_agent],
        instructions=ORCHESTRATOR_INSTRUCTIONS,
        additional_authorized_imports=["json"],
        max_steps=14,
    )
    return orchestrator


def call_multi_agent_system(orchestrator: CodeAgent, request_with_date: str) -> str:
    """Run the orchestrator on one customer request and return its text reply.

    Any failure is caught and turned into a graceful customer-facing message so a
    single problematic request never aborts the whole evaluation run.
    """
    try:
        result = orchestrator.run(request_with_date)
        return str(result)
    except Exception as exc:  # noqa: BLE001 - keep the batch run resilient
        print(f"ERROR handling request: {exc}")
        return (
            "We're sorry, but we were unable to process your request at this time. "
            "Please resubmit your order and we'll be happy to help."
        )


# Run your test scenarios by writing them here. Make sure to keep track of them.

def run_test_scenarios():

    print("Initializing Database...")
    init_database(db_engine)
    try:
        quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date")
    except Exception as e:
        print(f"FATAL: Error loading test data: {e}")
        return

    # Get initial state
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report = generate_financial_report(initial_date)
    current_cash = report["cash_balance"]
    current_inventory = report["inventory_value"]

    ############
    # INITIALIZE YOUR MULTI AGENT SYSTEM HERE
    ############
    if not OPENAI_API_KEY:
        print(
            "FATAL: No API key found. Set UDACITY_OPENAI_API_KEY (or OPENAI_API_KEY) "
            "in your environment/.env before running the multi-agent system."
        )
        return
    orchestrator = build_orchestrator()

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n=== Request {idx+1} ===")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance: ${current_cash:.2f}")
        print(f"Inventory Value: ${current_inventory:.2f}")

        # Process request
        request_with_date = f"{row['request']} (Date of request: {request_date})"

        ############
        # USE YOUR MULTI AGENT SYSTEM TO HANDLE THE REQUEST
        ############
        response = call_multi_agent_system(orchestrator, request_with_date)

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        print(f"Response: {response}")
        print(f"Updated Cash: ${current_cash:.2f}")
        print(f"Updated Inventory: ${current_inventory:.2f}")

        results.append(
            {
                "request_id": idx + 1,
                "request_date": request_date,
                "cash_balance": current_cash,
                "inventory_value": current_inventory,
                "response": response,
            }
        )

        time.sleep(1)

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    print("\n===== FINAL FINANCIAL REPORT =====")
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")

    # Save results
    pd.DataFrame(results).to_csv("test_results.csv", index=False)
    return results


if __name__ == "__main__":
    results = run_test_scenarios()
