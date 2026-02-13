import React, { useState, useEffect } from 'react'

const API_BASE = '/api'

function App() {
  const [categories, setCategories] = useState([])
  const [price, setPrice] = useState('')
  const [numReviews, setNumReviews] = useState('')
  const [discount, setDiscount] = useState('')
  const [category, setCategory] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    fetch(`${API_BASE}/categories`)
      .then(r => r.json())
      .then(data => {
        setCategories(data.categories || [])
        if (data.categories?.length > 0) setCategory(data.categories[0])
      })
      .catch(() => setCategories(['Laptops', 'Tablets', 'Phones']))
  }, [])

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')
    setResult(null)

    if (!price || !numReviews || !category) {
      setError('Please fill in all fields.')
      return
    }

    setLoading(true)
    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          price: parseFloat(price),
          num_reviews: parseInt(numReviews, 10),
          discount: parseInt(discount || '0', 10),
          category,
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        setError(data.error || 'Server error')
      } else {
        setResult(data)
      }
    } catch (err) {
      setError('Unable to reach the server. Make sure the API is running.')
    } finally {
      setLoading(false)
    }
  }

  const isPerformant = result?.prediction === 1
  const probability = result?.probabilities?.performant ?? 0

  return (
    <div className="app-container">
      <div className="header">
        <h1>Product Performance</h1>
        <p className="subtitle">KNN Classification Model</p>
      </div>

      <div className="main-layout">
        {/* Left — Form */}
        <div className="card panel-form">
          <form onSubmit={handleSubmit}>
            <div className="form-group">
              <label htmlFor="price">Price (Dhs)</label>
              <input
                id="price"
                type="number"
                step="0.01"
                min="0"
                placeholder="499.99"
                value={price}
                onChange={e => setPrice(e.target.value)}
              />
            </div>

            <div className="form-group">
              <label htmlFor="numReviews">Number of Reviews</label>
              <input
                id="numReviews"
                type="number"
                min="0"
                placeholder="42"
                value={numReviews}
                onChange={e => setNumReviews(e.target.value)}
              />
            </div>

            <div className="form-group">
              <label htmlFor="discount">Discount (%)</label>
              <input
                id="discount"
                type="number"
                min="0"
                max="100"
                placeholder="0"
                value={discount}
                onChange={e => setDiscount(e.target.value)}
              />
            </div>

            <div className="form-group">
              <label htmlFor="category">Category</label>
              <select
                id="category"
                value={category}
                onChange={e => setCategory(e.target.value)}
              >
                {categories.map(c => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </div>

            <button type="submit" className="btn-predict" disabled={loading}>
              {loading ? (
                <><span className="loading-spinner" />Analyzing...</>
              ) : (
                'Predict'
              )}
            </button>

            {error && <div className="error-msg">{error}</div>}
          </form>
        </div>

        {/* Right — Result */}
        <div className="panel-result">
          {result ? (
            <div className={`result-box ${isPerformant ? 'performant' : 'non-performant'}`}>
              <span className="result-icon">{isPerformant ? '●' : '○'}</span>
              <div className="result-label">
                {isPerformant ? 'Performant' : 'Non-performant'}
              </div>
              <div className="result-proba">
                {(probability * 100).toFixed(1)}% confidence
              </div>
              <div className="result-bar-container">
                <div
                  className="result-bar"
                  style={{ width: `${probability * 100}%` }}
                />
              </div>
            </div>
          ) : (
            <div className="result-placeholder">
              <span className="placeholder-icon">◎</span>
              <p>Enter product details and click <strong>Predict</strong></p>
            </div>
          )}
        </div>
      </div>

      <div className="footer">
        Research Project <span>·</span> KNN <span>·</span> React + FastAPI
      </div>
    </div>
  )
}

export default App
