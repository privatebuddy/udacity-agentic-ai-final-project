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


# ---------------------------------------------------------------------------
# Environment + model setup
# ---------------------------------------------------------------------------
import re
import difflib
from smolagents import CodeAgent, ToolCallingAgent, tool, OpenAIServerModel

# Load environment variables (UDACITY_OPENAI_API_KEY, optional MODEL_ID) from .env
dotenv.load_dotenv()

# OpenAI-compatible endpoint provided by Udacity/Vocareum (see README.md)
OPENAI_BASE_URL = "https://openai.vocareum.com/v1"
# Model is configurable via MODEL_ID; gpt-4o-mini is a good, inexpensive default.
MODEL_ID = os.getenv("MODEL_ID", "gpt-4o-mini")
# NOTE: the key is read from the environment / .env file - never hardcoded.
OPENAI_API_KEY = os.getenv("UDACITY_OPENAI_API_KEY")

if not OPENAI_API_KEY:
    # The module still imports (so tools/tests can run offline); the placeholder
    # only fails if an agent actually tries to call the LLM.
    print(
        "WARN: UDACITY_OPENAI_API_KEY is not set. The agents will import fine, but "
        "any live LLM call will fail until you add the key to your .env file."
    )


def _build_model() -> OpenAIServerModel:
    """Instantiate the shared OpenAI-compatible chat model used by every agent."""
    return OpenAIServerModel(
        model_id=MODEL_ID,
        api_base=OPENAI_BASE_URL,
        # Fall back to a clearly-invalid placeholder so module import never crashes
        # when the key is missing; real requests then surface a normal auth error.
        api_key=OPENAI_API_KEY or "MISSING_KEY",
    )


# ---------------------------------------------------------------------------
# Orchestrator helper tool (NOT a database tool)
# ---------------------------------------------------------------------------
@tool
def match_item_name(description: str) -> dict:
    """Match a free-text product description to the single closest catalog item.

    This is the critical name-normalisation step. `create_transaction` and
    `get_stock_level` look items up by an EXACT string, so a customer phrase such
    as "A4 glossy paper" must be resolved to the verbatim catalog name
    ("Glossy paper") before any database tool is called, or the lookup silently
    finds the wrong row (or none). Matching combines word-overlap scoring with
    difflib's character-level similarity ratio and returns the best candidate
    from `paper_supplies`.

    Args:
        description: The customer's free-text description of ONE product
            (e.g. "500 sheets of colorful poster paper" or "heavy cardstock").

    Returns:
        dict: {"item_name": exact catalog name, "unit_price": float,
               "category": str, "confidence": float in [0, 1]}.
    """
    text_desc = description.lower()
    # Tokenise the query into words; shared keywords are the strongest signal for
    # identifying the product, so we score them separately from raw similarity.
    desc_words = set(re.findall(r"[a-z0-9]+", text_desc))

    best_item = paper_supplies[0]
    best_score = -1.0
    for item in paper_supplies:
        name = item["item_name"].lower()
        name_words = set(re.findall(r"[a-z0-9]+", name))
        # Word-overlap: fraction of the catalog name's words present in the query.
        overlap = len(name_words & desc_words) / max(len(name_words), 1)
        # Character-level similarity catches near-spellings and word ordering.
        ratio = difflib.SequenceMatcher(None, name, text_desc).ratio()
        # Weight overlap higher than raw similarity - matching keywords matters most.
        score = 0.7 * overlap + 0.3 * ratio
        if score > best_score:
            best_score = score
            best_item = item

    return {
        "item_name": best_item["item_name"],
        "unit_price": float(best_item["unit_price"]),
        "category": best_item["category"],
        "confidence": round(float(best_score), 3),
    }


# ---------------------------------------------------------------------------
# Inventory agent tools (thin wrappers around the database helpers)
# ---------------------------------------------------------------------------
@tool
def check_all_inventory(as_of_date: str) -> dict:
    """Return a snapshot of every in-stock item as of a given date.

    Args:
        as_of_date: ISO date (YYYY-MM-DD) used as the inventory cutoff.

    Returns:
        dict: Mapping of exact item name -> units currently in stock.
    """
    return get_all_inventory(as_of_date)


@tool
def check_stock_level(item_name: str, as_of_date: str) -> int:
    """Return the units of one item in stock as of a given date.

    Args:
        item_name: EXACT catalog item name (resolve with `match_item_name` first).
        as_of_date: ISO date (YYYY-MM-DD) used as the cutoff.

    Returns:
        int: Net units in stock (0 if the item was never stocked).
    """
    stock_df = get_stock_level(item_name, as_of_date)
    if stock_df.empty:
        return 0
    return int(stock_df["current_stock"].iloc[0])


@tool
def estimate_delivery_date(input_date_str: str, quantity: int) -> str:
    """Estimate the supplier delivery date for an order of a given size.

    Larger orders take longer to arrive. Used by the inventory agent to plan
    restock timing and by the quoting agent to sanity-check whether the
    customer's requested date is achievable.

    Args:
        input_date_str: Order/start date in ISO format (YYYY-MM-DD).
        quantity: Number of units being ordered.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    return get_supplier_delivery_date(input_date_str, quantity)


@tool
def check_cash_balance(as_of_date: str) -> float:
    """Return the company cash balance as of a given date.

    Args:
        as_of_date: ISO date (YYYY-MM-DD) used as the cutoff.

    Returns:
        float: Net cash available.
    """
    return float(get_cash_balance(as_of_date))


@tool
def place_stock_order(item_name: str, quantity: int, unit_cost: float, date: str) -> str:
    """Place a supplier restock order, but only if the company can afford it.

    Records a 'stock_orders' transaction for `item_name`. Before writing, it reads
    the current cash balance and REFUSES the order when the purchase cost would
    drive cash negative (the reorder guard). A low-cash company may therefore be
    unable to restock, which can in turn force the quoting agent to reject.

    Args:
        item_name: EXACT catalog item name.
        quantity: Units to reorder from the supplier.
        unit_cost: Per-unit purchase cost (the catalog unit price).
        date: Order date in ISO format (YYYY-MM-DD).

    Returns:
        str: Confirmation with the expected delivery date, or a refusal reason.
    """
    total_cost = float(quantity) * float(unit_cost)
    available_cash = get_cash_balance(date)
    # Reorder guard: never spend more cash than the company currently holds.
    if total_cost > available_cash:
        return (
            f"REORDER DECLINED for {quantity} x '{item_name}': cost ${total_cost:.2f} "
            f"exceeds available cash ${available_cash:.2f}."
        )
    create_transaction(item_name, "stock_orders", quantity, total_cost, date)
    delivery_date = get_supplier_delivery_date(date, quantity)
    return (
        f"REORDER PLACED: {quantity} x '{item_name}' for ${total_cost:.2f}; "
        f"expected delivery {delivery_date}."
    )


# ---------------------------------------------------------------------------
# Quoting agent tools
# ---------------------------------------------------------------------------
@tool
def lookup_quote_history(search_terms: list, limit: int = 5) -> list:
    """Look up similar past quotes to inform pricing and bulk-discount decisions.

    Args:
        search_terms: Keywords to match against past requests/explanations
            (e.g. ["cardstock", "bulk", "party"]).
        limit: Maximum number of historical quotes to return.

    Returns:
        list: Matching historical quote records (amount, explanation, metadata).
    """
    return search_quote_history(search_terms, limit)


# ---------------------------------------------------------------------------
# Sales / transaction agent tools
# ---------------------------------------------------------------------------
@tool
def record_sale(item_name: str, quantity: int, total_price: float, date: str) -> str:
    """Record a confirmed sale for one approved line item.

    Only call this AFTER the quoting agent has approved the order. Writes a
    'sales' transaction, which both books revenue and decrements stock.

    Args:
        item_name: EXACT catalog item name.
        quantity: Units sold to the customer.
        total_price: Total charged for this line item (after any discount).
        date: Sale date in ISO format (YYYY-MM-DD).

    Returns:
        str: Confirmation including the new transaction id.
    """
    tx_id = create_transaction(item_name, "sales", quantity, total_price, date)
    return f"SALE RECORDED (tx #{tx_id}): {quantity} x '{item_name}' for ${total_price:.2f}."


@tool
def get_financial_summary(as_of_date: str) -> dict:
    """Confirm the company's cash/asset position after finalising an order.

    Returns only high-level totals so no internal detail (profit margins, top
    sellers) can leak into customer-facing text.

    Args:
        as_of_date: ISO date (YYYY-MM-DD) for the report.

    Returns:
        dict: {"cash_balance": float, "inventory_value": float, "total_assets": float}.
    """
    report = generate_financial_report(as_of_date)
    return {
        "cash_balance": round(float(report["cash_balance"]), 2),
        "inventory_value": round(float(report["inventory_value"]), 2),
        "total_assets": round(float(report["total_assets"]), 2),
    }


# ---------------------------------------------------------------------------
# Agents: 1 orchestrator (CodeAgent) + 3 workers (ToolCallingAgent) = 4 total
# ---------------------------------------------------------------------------
_ORCHESTRATOR = None  # cached singleton so the agent graph is built only once


def _build_orchestrator() -> CodeAgent:
    """Construct the 4-agent system and return the orchestrator.

    The orchestrator owns no database tools; it only normalises item names
    (`match_item_name`) and delegates to the three worker agents in a fixed
    order: inventory -> quoting -> (if approved) sales.
    """
    model = _build_model()

    inventory_agent = ToolCallingAgent(
        tools=[
            check_all_inventory,
            check_stock_level,
            estimate_delivery_date,
            check_cash_balance,
            place_stock_order,
        ],
        model=model,
        name="inventory_agent",
        description=(
            "Checks stock for each requested item as of the request date. For any "
            "item short on stock it checks the cash balance and, only if affordable, "
            "places a supplier reorder (never letting cash go negative), then reports "
            "the resulting availability and delivery timeline. Input: the exact item "
            "names, quantities, unit prices and request date. Output: per-item stock "
            "status, any reorders placed, and earliest fulfilment dates."
        ),
        max_steps=12,
    )

    quoting_agent = ToolCallingAgent(
        tools=[lookup_quote_history, estimate_delivery_date],
        model=model,
        name="quoting_agent",
        description=(
            "The SINGLE decision point that approves or rejects an order. Prices each "
            "line item from its unit price, applies a bulk discount for large orders "
            "(informed by similar past quotes via lookup_quote_history), and compares "
            "the achievable delivery date against the customer's requested date. "
            "Approves with a total price and a short rationale, or rejects with a clear "
            "reason. The ONLY valid rejection reasons are insufficient stock and/or an "
            "impossible delivery timeline. Input: items, quantities, unit prices, the "
            "inventory agent's findings, and the customer's requested date."
        ),
        max_steps=12,
    )

    sales_agent = ToolCallingAgent(
        tools=[record_sale, get_financial_summary],
        model=model,
        name="sales_agent",
        description=(
            "Runs ONLY after the quoting agent approves. Records one 'sales' "
            "transaction per approved line item using record_sale, then calls "
            "get_financial_summary to confirm the updated cash/inventory state. "
            "Input: approved items, quantities, per-item prices and the date. "
            "Output: a confirmation of the booked sale(s)."
        ),
        max_steps=12,
    )

    orchestrator = CodeAgent(
        tools=[match_item_name],
        model=model,
        managed_agents=[inventory_agent, quoting_agent, sales_agent],
        additional_authorized_imports=["re", "json", "math"],
        max_steps=18,
        name="orchestrator",
        description="Coordinates the paper-company quoting workflow end to end.",
    )
    return orchestrator


def get_orchestrator() -> CodeAgent:
    """Return the cached orchestrator, building the agent system on first use."""
    global _ORCHESTRATOR
    if _ORCHESTRATOR is None:
        _ORCHESTRATOR = _build_orchestrator()
    return _ORCHESTRATOR


# Instructions the orchestrator follows for EVERY customer request. Kept explicit
# so the fixed pipeline (parse -> match -> inventory -> quote -> sales) is honoured
# and no internal-only data leaks into the customer-facing reply.
ORCHESTRATOR_INSTRUCTIONS = """You are the orchestrator for the Beaver's Choice Paper Company.
Handle the customer request below by following these steps EXACTLY:

1. Read the request text and extract each requested line item as
   {{"description": <text>, "quantity": <int>}}. The request date appears as
   "(Date of request: YYYY-MM-DD)"; use it as `as_of_date` for every tool call.
2. For EACH line item, call `match_item_name(description)` to resolve the exact
   catalog name, unit price and category. Always use the returned exact item_name
   in every downstream step - the database only matches verbatim names.
3. Call `inventory_agent` with the matched items (exact names, quantities, unit
   prices) and the request date. Ask it for per-item stock status, whether any
   reorder was placed, and the earliest fulfilment date for each item.
4. Call `quoting_agent` with the items, quantities, unit prices, the inventory
   agent's findings, and the customer's requested delivery date. It must either
   APPROVE (returning a total price + rationale, with a bulk discount for large
   orders) or REJECT (with a clear reason - only insufficient stock and/or an
   impossible timeline are valid reasons).
5. If and ONLY if the quote is APPROVED, call `sales_agent` with the approved
   items, quantities, per-item prices and the date to record the sale(s).
6. Return a single customer-facing message via final_answer that includes: the
   items and quantities, the total price and any discount rationale, and the
   delivery date - OR, if rejected, a clear explanation of why. Do NOT include
   internal data such as profit margins, raw error messages, cash balances, or
   other customers' information.

Customer request:
{request}
"""


def call_your_multi_agent_system(request_with_date: str) -> str:
    """Run the full multi-agent pipeline for one customer request.

    Args:
        request_with_date: The raw customer request text with the request date
            appended as "(Date of request: YYYY-MM-DD)".

    Returns:
        str: The final customer-facing response (quote confirmation or rejection).
    """
    orchestrator = get_orchestrator()
    task = ORCHESTRATOR_INSTRUCTIONS.format(request=request_with_date)
    try:
        result = orchestrator.run(task)
        return str(result)
    except Exception as exc:
        # Never surface stack traces or internal errors to the customer.
        print(f"ERROR (multi-agent system): {exc}")
        return (
            "We're sorry, but we were unable to process your request at this time. "
            "Please resend your order and we'll be happy to help."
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
    ############
    ############
    # INITIALIZE YOUR MULTI AGENT SYSTEM HERE
    ############
    ############
    ############
    # Build the 4-agent system once up front so any configuration error surfaces
    # before the request loop starts.
    get_orchestrator()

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
        ############
        ############
        # USE YOUR MULTI AGENT SYSTEM TO HANDLE THE REQUEST
        ############
        ############
        ############

        response = call_your_multi_agent_system(request_with_date)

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
