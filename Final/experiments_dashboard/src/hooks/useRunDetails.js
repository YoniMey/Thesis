import { useState, useEffect } from 'react'

/**
 * Lazy-load a run detail JSON file from public/data/details/.
 *
 * @param {string|null} detailFile - relative path like "data/details/some_run.json"
 * @returns {{ data: object|null, loading: boolean, error: string|null }}
 */
export function useRunDetails(detailFile) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  useEffect(() => {
    if (!detailFile) {
      setData(null)
      return
    }

    let cancelled = false
    setLoading(true)
    setError(null)

    // Files are served from public/ by Vite at the base URL
    const url = `${import.meta.env.BASE_URL}${detailFile}`

    fetch(url)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        return res.json()
      })
      .then((json) => {
        if (!cancelled) {
          setData(json)
          setLoading(false)
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err.message)
          setLoading(false)
        }
      })

    return () => { cancelled = true }
  }, [detailFile])

  return { data, loading, error }
}
