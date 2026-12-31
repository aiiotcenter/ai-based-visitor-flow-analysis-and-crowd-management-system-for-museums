
import { useState, useEffect, useRef } from 'react'
import './App.css'

const API_URL = 'http://127.0.0.1:8000'

function App() {
  const [video, setVideo] = useState(null)
  const [preview, setPreview] = useState(null)
  const [result, setResult] = useState(null)
  const [analyzing, setAnalyzing] = useState(false)
  const [stopping, setStopping] = useState(false)
  const [progress, setProgress] = useState(0)
  const [jobId, setJobId] = useState(null)
  const [error, setError] = useState('')
  const [stats, setStats] = useState(null)
  const [timeline, setTimeline] = useState([])
  const [videoFps, setVideoFps] = useState(30)
  const [performance, setPerformance] = useState(null)

  // Restore the saved theme
  const [theme, setTheme] = useState(() => {
    return localStorage.getItem('museum-theme') === 'light'
      ? 'light'
      : 'dark'
  })

  const fileInput = useRef(null)
  const analyzedVideo = useRef(null)

  // Apply and save the selected theme
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    localStorage.setItem('museum-theme', theme)
  }, [theme])

  const toggleTheme = () => {
    setTheme(previous =>
      previous === 'dark' ? 'light' : 'dark'
    )
  }

  // Select and preview a video
  const selectVideo = (file) => {
    if (!file || analyzing) return

    if (!file.type.startsWith('video/') &&
        !/\.(mp4|avi|mov|mkv|webm)$/i.test(file.name)) {
      setError('Please select a valid video file.')
      return
    }

    setVideo(file)
    setPreview(URL.createObjectURL(file))
    setResult(null)
    setStats(null)
    setTimeline([])
    setPerformance(null)
    setProgress(0)
    setError('')
    setJobId(null)
    setStopping(false)
  }

  // Release the previous preview URL
  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview)
    }
  }, [preview])

  // Upload video and start analysis
  const startAnalysis = async () => {
    if (!video || analyzing) return

    setAnalyzing(true)
    setStopping(false)
    setProgress(0)
    setError('')
    setResult(null)
    setStats(null)
    setTimeline([])
    setPerformance(null)
    setJobId(null)

    const formData = new FormData()
    formData.append('video', video)

    try {
      const response = await fetch(`${API_URL}/analyze`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        throw new Error('Failed to start analysis.')
      }

      const data = await response.json()
      setJobId(data.job_id)

    } catch (err) {
      setError(err.message)
      setAnalyzing(false)
    }
  }

  // Monitor analysis progress
  useEffect(() => {
    if (!jobId || !analyzing) return

    let active = true
    let timer

    const checkStatus = async () => {
      try {
        const response = await fetch(
          `${API_URL}/status/${jobId}`
        )

        if (!response.ok) {
          throw new Error('Unable to retrieve analysis status.')
        }

        const data = await response.json()

        if (!active) return

        setProgress(data.progress ?? 0)

        if (data.status === 'completed') {

          // Retrieve frame-level analytics once
          const timelineResponse = await fetch(
            `${API_URL}/timeline/${jobId}`
          )

          if (!timelineResponse.ok) {
            throw new Error('Unable to retrieve video analytics.')
          }

          const timelineData = await timelineResponse.json()

          if (!active) return

          if (!Array.isArray(timelineData.timeline) ||
              timelineData.timeline.length === 0) {
            throw new Error('Video analytics are empty.')
          }

          setTimeline(timelineData.timeline)
          setVideoFps(timelineData.video_fps || 30)

          setPerformance({
            analysis_time: timelineData.analysis_time,
            processing_fps: timelineData.processing_fps,
            total_frames: timelineData.total_frames
          })

          setResult(`${API_URL}${data.video_url}`)
          setProgress(100)
          setAnalyzing(false)
          setStopping(false)

        } else if (data.status === 'cancelled') {

          setAnalyzing(false)
          setStopping(false)
          setProgress(0)
          setStats(null)
          setTimeline([])
          setPerformance(null)

        } else if (data.status === 'error') {

          setError(data.error || 'Analysis failed.')
          setAnalyzing(false)
          setStopping(false)

        } else {

          timer = setTimeout(checkStatus, 1000)

        }

      } catch (err) {
        if (active) {
          setError(err.message)
          setAnalyzing(false)
          setStopping(false)
        }
      }
    }

    checkStatus()

    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [jobId, analyzing])

  // Synchronize statistics with analyzed video playback
  useEffect(() => {
    const player = analyzedVideo.current

    if (!player || !result || timeline.length === 0) {
      return
    }

    let active = true
    let frameCallbackId = null

    const updateStatistics = (currentTime) => {
      if (!active) return

      const frameIndex = Math.min(
        timeline.length - 1,
        Math.max(
          0,
          Math.floor(currentTime * videoFps + 0.0001)
        )
      )

      const frameStats = timeline[frameIndex]

      if (frameStats) {
        setStats(frameStats)
      }
    }

    const syncCurrentTime = () => {
      updateStatistics(player.currentTime)
    }

    // Use the actual displayed video frame when supported
    const onVideoFrame = (now, metadata) => {
      if (!active) return

      updateStatistics(metadata.mediaTime)

      frameCallbackId = player.requestVideoFrameCallback(
        onVideoFrame
      )
    }

    player.addEventListener('loadeddata', syncCurrentTime)
    player.addEventListener('seeked', syncCurrentTime)
    player.addEventListener('pause', syncCurrentTime)
    player.addEventListener('ended', syncCurrentTime)

    if ('requestVideoFrameCallback' in player) {

      frameCallbackId = player.requestVideoFrameCallback(
        onVideoFrame
      )

    } else {

      // Fallback for older browsers
      player.addEventListener('timeupdate', syncCurrentTime)

    }

    if (player.readyState >= 2) {
      syncCurrentTime()
    }

    return () => {
      active = false

      player.removeEventListener('loadeddata', syncCurrentTime)
      player.removeEventListener('seeked', syncCurrentTime)
      player.removeEventListener('pause', syncCurrentTime)
      player.removeEventListener('ended', syncCurrentTime)
      player.removeEventListener('timeupdate', syncCurrentTime)

      if (frameCallbackId !== null &&
          'cancelVideoFrameCallback' in player) {
        player.cancelVideoFrameCallback(frameCallbackId)
      }
    }

  }, [result, timeline, videoFps])

  // Stop the current analysis
  const stopAnalysis = async () => {
    if (!jobId || stopping) return

    setStopping(true)

    try {
      const response = await fetch(
        `${API_URL}/stop/${jobId}`,
        { method: 'POST' }
      )

      if (!response.ok) {
        throw new Error('Unable to stop analysis.')
      }

    } catch (err) {
      setError(err.message)
      setStopping(false)
    }
  }

  return (
    <div className="app">

      {/* Header */}

      <header className="header">
        <div className="brand">

          <div className="logo">
            <svg
              width="25"
              height="25"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.7"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M3 9L12 3L21 9H3Z" />
              <path d="M5 11V19" />
              <path d="M10 11V19" />
              <path d="M14 11V19" />
              <path d="M19 11V19" />
              <path d="M3 21H21" />
            </svg>
          </div>

          <div>
            <h1>Museum Analytics</h1>
            <p>Visitor Flow & Crowd Management</p>
          </div>

        </div>

        {/* Theme Switch */}

        <button
          type="button"
          className="theme-toggle"
          onClick={toggleTheme}
          title={theme === 'dark'
            ? 'Switch to light mode'
            : 'Switch to dark mode'}
          aria-label={theme === 'dark'
            ? 'Switch to light mode'
            : 'Switch to dark mode'}
        >
          {theme === 'dark' ? (
            <>
              <svg
                width="19"
                height="19"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.7"
                strokeLinecap="round"
                aria-hidden="true"
              >
                <circle cx="12" cy="12" r="4" />
                <path d="M12 2V4" />
                <path d="M12 20V22" />
                <path d="M2 12H4" />
                <path d="M20 12H22" />
                <path d="M4.9 4.9L6.3 6.3" />
                <path d="M17.7 17.7L19.1 19.1" />
                <path d="M4.9 19.1L6.3 17.7" />
                <path d="M17.7 6.3L19.1 4.9" />
              </svg>
              <span>Light Mode</span>
            </>
          ) : (
            <>
              <svg
                width="19"
                height="19"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.7"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M20.9 13.3A9 9 0 0 1 10.7 3.1
                         A9 9 0 1 0 20.9 13.3Z" />
              </svg>
              <span>Dark Mode</span>
            </>
          )}
        </button>

      </header>

      <main className="dashboard">

        {/* Page Heading */}

        <section className="page-heading">
          <h2>Visitor Analytics</h2>
          <p>
            Monitor visitor activity and crowd density
            in museum spaces.
          </p>
        </section>

        {/* Video Upload */}

        <section className="upload-panel panel">
          <h3>Video Analysis</h3>

          <div
            className="upload-area"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              selectVideo(e.dataTransfer.files[0])
            }}
          >
            <div className="upload-icon">↑</div>

            <h4>
              {video ? video.name : 'Upload Museum Video'}
            </h4>

            <p>
              {video
                ? `${(video.size / 1024 / 1024).toFixed(2)} MB`
                : 'Drag and drop your video here'}
            </p>

            <input
              type="file"
              accept="video/*,.avi,.mkv"
              ref={fileInput}
              hidden
              disabled={analyzing}
              onChange={(e) => {
                selectVideo(e.target.files[0])
                e.target.value = ''
              }}
            />

            <button
              className="secondary-button"
              disabled={analyzing}
              onClick={() => fileInput.current.click()}
            >
              {video ? 'Change Video' : 'Browse Files'}
            </button>

            <small>MP4, AVI, MOV, MKV</small>
          </div>

          <div className="action-buttons">

            <button
              className="primary-button"
              disabled={!video || analyzing}
              onClick={startAnalysis}
            >
              {stopping
                ? 'Stopping...'
                : analyzing
                  ? 'Analyzing...'
                  : '▶ Start Analysis'}
            </button>

            <button
              className="stop-button"
              disabled={!analyzing || !jobId || stopping}
              onClick={stopAnalysis}
            >
              {stopping ? 'Stopping...' : '■ Stop Analysis'}
            </button>

          </div>

          {(analyzing || progress > 0) && (
            <div className="progress-section">

              <div className="progress-label">
                <span>
                  {stopping
                    ? 'Stopping Analysis'
                    : result
                      ? 'Analysis Completed'
                      : 'Analysis Progress'}
                </span>

                <span>{Math.round(progress)}%</span>
              </div>

              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${progress}%` }}
                />
              </div>

            </div>
          )}

          {error && <div className="error">{error}</div>}

        </section>

        {/* Visitor Statistics */}

        <section className="stats-grid">

          <div className="stat-card">
            <span>Current Visitors</span>
            <strong>{stats?.current_count ?? '—'}</strong>
            <small>Visitors in the current frame</small>
          </div>

          <div className="stat-card">
            <span>Average Visitors</span>
            <strong>
              {stats?.average_count?.toFixed(1) ?? '—'}
            </strong>
            <small>Average up to current time</small>
          </div>

          <div className="stat-card">
            <span>Peak Visitors</span>
            <strong>{stats?.peak_count ?? '—'}</strong>
            <small>Maximum up to current time</small>
          </div>

          <div className="stat-card">
            <span>Crowd Level</span>
            <strong className={
              `crowd-${stats?.crowd_level?.toLowerCase() || 'none'}`
            }>
              {stats?.crowd_level ?? '—'}
            </strong>
            <small>Current estimated crowd density</small>
          </div>

        </section>

        {/* Video Comparison */}

        <section className="video-grid">

          <div className="panel video-panel">
            <h3>Original Video</h3>

            {preview ? (
              <video src={preview} controls />
            ) : (
              <div className="video-placeholder">
                <span>▷</span>
                <p>No video uploaded</p>
              </div>
            )}
          </div>

          <div className="panel video-panel">
            <h3>Analyzed Video</h3>

            {result ? (
              <video
                ref={analyzedVideo}
                src={result}
                controls
                preload="auto"
              />
            ) : (
              <div className="video-placeholder">
                <span>◎</span>
                <p>
                  {stopping
                    ? 'Stopping analysis...'
                    : analyzing
                      ? 'Processing video...'
                      : 'Analysis results will appear here'}
                </p>
              </div>
            )}

            {result && (
              <div className="action-buttons">

                <a
                  className="download-button"
                  href={`${API_URL}/download/${jobId}`}
                >
                  Download Analyzed Video
                </a>

                <a
                  className="download-button"
                  href={`${API_URL}/analytics/${jobId}`}
                >
                  Download Analytics CSV
                </a>

              </div>
            )}

          </div>

        </section>

        {/* Analysis Performance */}

        {performance && (
          <section className="panel density-panel">
            <h3>Analysis Performance</h3>

            <div className="stats-grid">

              <div className="stat-card">
                <span>Analysis Time</span>
                <strong>
                  {performance.analysis_time?.toFixed(2)} s
                </strong>
                <small>Total processing duration</small>
              </div>

              <div className="stat-card">
                <span>Processing FPS</span>
                <strong>
                  {performance.processing_fps?.toFixed(2)}
                </strong>
                <small>Processed frames per second</small>
              </div>

              <div className="stat-card">
                <span>Processed Frames</span>
                <strong>{performance.total_frames}</strong>
                <small>Total analyzed video frames</small>
              </div>

              <div className="stat-card">
                <span>Original Video FPS</span>
                <strong>{videoFps.toFixed(2)}</strong>
                <small>Original video frame rate</small>
              </div>

            </div>

          </section>
        )}

        {/* Crowd Density Guide */}

        <section className="panel density-panel">
          <h3>Crowd Density Guide</h3>

          <div className="density-legend">

            <div>
              <span className="dot green" />
              Low Density
            </div>

            <div>
              <span className="dot yellow" />
              Medium Density
            </div>

            <div>
              <span className="dot red" />
              High Density
            </div>

          </div>

        </section>

      </main>

      {/* Footer */}

      <footer>
        AI-Based Visitor Flow Analysis and Crowd
        Management System for Museums
        <br />
        Selda Koç · Graduation Project
      </footer>

    </div>
  )
}

export default App
