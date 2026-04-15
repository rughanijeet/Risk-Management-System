# Import arch library
from arch import arch_model
# Mean zero
g1 = arch_model(single_stock_returns*100, vol='GARCH', mean='Zero', p=1, q=1, dist='Normal')
model = g1.fit()
# Model output
print(model)
# Extract the conditional volatility
conditional_volatility = model.conditional_volatility

# Annualize the volatility (assuming 252 trading days)
annualized_volatility = conditional_volatility * np.sqrt(252)
# Plot using plotly.graph_objects
fig = go.Figure()

# Add trace for annualized volatility
fig.add_trace(go.Scatter(
    x=single_stock_returns.index, 
    y=annualized_volatility,
    mode='lines', 
    name='Annualized Volatility',
    line=dict(color='blue')
))

# Update layout with titles and axis labels
fig.update_layout(
    title='Annualized Volatility from GARCH(1,1) Model',
    xaxis_title='Date',
    yaxis_title='Annualized Volatility',
    # template='plotly_dark',
    width=1000,
    height=600,
    showlegend=True
)

# Show the plot
fig.show()
# Forecast volatility for the next 60 days
model_forecast = model.forecast(horizon=60)

# Extract the forecasted volatility, annualize it (assuming 252 trading days)
forecasted_volatility = np.sqrt(model_forecast.variance.iloc[-1] * 252)

# Create a DataFrame for the forecasted volatility
fdf = pd.DataFrame(forecasted_volatility)
fdf.columns = ['Cond_Vol']
fdf.index = pd.date_range(start=single_stock_returns.index[-1], periods=60, freq='D')

# Plot forecasted volatility using plotly.graph_objects
fig = go.Figure()

# Add the forecasted volatility trace
fig.add_trace(go.Scatter(
    x=fdf.index,
    y=fdf['Cond_Vol'],
    mode='lines+markers',
    name='Forecasted Volatility',
    line=dict(color='red'),
    marker=dict(symbol='circle', size=8)
))

# Add titles and labels
fig.update_layout(
    title='GARCH(1,1) Forecasted Volatility for Next 60 Days',
    xaxis_title='Date',
    yaxis_title='Annualized Volatility',
    # template='plotly_dark',
    width=1000,
    height=600,
    showlegend=True
)

# Show the plot
fig.show()