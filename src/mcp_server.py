from mcp.server.mcpserver import MCPServer

mcp = MCPServer("EcommerceSupportServer")


ORDERS_DB = {
    "ORD123": {"item": "Wireless Headphones", "status": "Delivered", "amount": 2499, "refunded": False},
    "ORD124": {"item": "Smart Watch", "status": "Delivered", "amount": 4999, "refunded": False},
    "ORD125": {"item": "Mechanical Keyboard", "status": "Shipped", "amount": 3200, "refunded": False}
}

@mcp.tool()
def check_order_status(order_id: str) -> str:
    """Order ID se database mein order ki current details check karta hai."""
    order = ORDERS_DB.get(order_id.upper())
    if not order:
        return f"Error: Order ID {order_id} database mein nahi mila."
    return f"Item: {order['item']} | Status: {order['status']} | Amount: Rs.{order['amount']} | Refunded: {order['refunded']}"

@mcp.tool()
def process_refund(order_id: str) -> str:
    """Customer ke order ka refund initiate karta hai aur database update karta hai."""
    order_id = order_id.upper()
    if order_id not in ORDERS_DB:
        return f"Error: Order ID {order_id} invalid hai."
    if ORDERS_DB[order_id]["refunded"]:
        return f"Order {order_id} ka refund pehle hi process ho chuka hai."
    
    ORDERS_DB[order_id]["refunded"] = True
    return f"SUCCESS: Order {order_id} (Rs.{ORDERS_DB[order_id]['amount']}) ka instant refund initiate kar diya gaya hai!"

if __name__ == "__main__":
    print(check_order_status("ORD123"))
    print(process_refund("ORD123"))