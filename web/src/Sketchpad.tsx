import { useEffect, useRef, useState } from 'react'
import type { PointerEvent } from 'react'
import { ImagePlus, Pencil, Trash2, Undo2, Upload } from 'lucide-react'

type Point = { x: number; y: number }
const width = 600
const height = 285

export function Sketchpad({ onChange, onFile, onMode, canvasRef, disabled }: {
  onChange: (hasDrawing: boolean) => void
  onFile: (file: File | null) => void
  onMode: (mode: 'draw' | 'upload') => void
  canvasRef: React.RefObject<HTMLCanvasElement | null>
  disabled: boolean
}) {
  const [mode, setMode] = useState<'draw' | 'upload'>('draw')
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [count, setCount] = useState(0)
  const [dragging, setDragging] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)
  const snapshots = useRef<ImageData[]>([])
  const point = useRef<Point | null>(null)
  const pointer = useRef<number | null>(null)

  useEffect(() => {
    if (!file) {
      setPreview('')
      return
    }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function chooseMode(value: 'draw' | 'upload') {
    if (value === mode) return
    setMode(value)
    onMode(value)
  }

  function chooseFile(value: File | null) {
    setFile(value)
    onFile(value)
    if (!value && fileInput.current) fileInput.current.value = ''
  }

  function coordinates(event: PointerEvent<HTMLCanvasElement>) {
    const bounds = event.currentTarget.getBoundingClientRect()
    return { x: (event.clientX - bounds.left) * width / bounds.width, y: (event.clientY - bounds.top) * height / bounds.height }
  }

  function ink(event: PointerEvent<HTMLCanvasElement>) {
    const context = event.currentTarget.getContext('2d')
    if (!context || !point.current) return
    const next = coordinates(event)
    context.lineWidth = 26
    context.lineJoin = 'round'
    context.lineCap = 'round'
    context.strokeStyle = '#17392f'
    context.fillStyle = context.strokeStyle
    if (point.current.x === next.x && point.current.y === next.y) {
      context.beginPath()
      context.arc(next.x, next.y, context.lineWidth / 2, 0, Math.PI * 2)
      context.fill()
    } else {
      context.beginPath()
      context.moveTo(point.current.x, point.current.y)
      context.lineTo(next.x, next.y)
      context.stroke()
    }
    point.current = next
  }

  function start(event: PointerEvent<HTMLCanvasElement>) {
    if (disabled || pointer.current !== null || event.button !== 0) return
    const context = event.currentTarget.getContext('2d', { willReadFrequently: true })
    if (!context) return
    snapshots.current.push(context.getImageData(0, 0, width, height))
    setCount(snapshots.current.length)
    event.currentTarget.setPointerCapture(event.pointerId)
    pointer.current = event.pointerId
    point.current = coordinates(event)
    ink(event)
    onChange(true)
  }

  function end(event: PointerEvent<HTMLCanvasElement>) {
    if (pointer.current !== event.pointerId) return
    point.current = null
    pointer.current = null
  }

  function undo() {
    const snapshot = snapshots.current.pop()
    if (!snapshot) return
    canvasRef.current?.getContext('2d')?.putImageData(snapshot, 0, 0)
    setCount(snapshots.current.length)
    onChange(snapshots.current.length > 0)
  }

  function clear() {
    snapshots.current = []
    canvasRef.current?.getContext('2d')?.clearRect(0, 0, width, height)
    setCount(0)
    onChange(false)
  }

  return <>
    <div className="input-switch" aria-label="Input method">
      <button type="button" disabled={disabled} aria-pressed={mode === 'draw'} onClick={() => chooseMode('draw')}><Pencil size={16} /> Draw</button>
      <button type="button" disabled={disabled} aria-pressed={mode === 'upload'} onClick={() => chooseMode('upload')}><Upload size={16} /> Upload</button>
    </div>
    <div hidden={mode !== 'draw'}>
      <div className={'canvas-wrap' + (count ? ' has-ink' : '')}>
        <div className="canvas-cross" aria-hidden="true" />
        <canvas ref={canvasRef} width={width} height={height} aria-label="Draw a digit on the canvas" onPointerDown={start}
          onPointerMove={event => { if (event.pointerId === pointer.current) ink(event) }}
          onPointerUp={end} onPointerCancel={end} onLostPointerCapture={end} />
        {!count && <div className="canvas-hint" aria-hidden="true"><Pencil size={22} /><strong>Draw a digit here</strong><span>Use your mouse, trackpad, or finger</span></div>}
      </div>
      <div className="canvas-tools">
        <span>For ۰, draw a small dot.</span>
        <button type="button" onClick={undo} disabled={!count || disabled}><Undo2 size={16} /> Undo</button>
        <button type="button" onClick={clear} disabled={!count || disabled}><Trash2 size={16} /> Clear</button>
      </div>
    </div>
    <div hidden={mode !== 'upload'}>
      <div className={'upload-zone' + (dragging ? ' dragging' : '')}
        onDragOver={event => { event.preventDefault(); if (!disabled) setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={event => {
          event.preventDefault()
          setDragging(false)
          if (!disabled && event.dataTransfer.files[0]) chooseFile(event.dataTransfer.files[0])
        }}>
        {preview ? <img src={preview} alt="Selected digit image" /> : <ImagePlus size={28} aria-hidden="true" />}
        <strong>{file ? file.name : 'Drop an image here'}</strong>
        <button type="button" className="secondary" disabled={disabled} onClick={() => fileInput.current?.click()}>{file ? 'Replace image' : 'Choose image'}</button>
        <input ref={fileInput} type="file" hidden accept="image/*" aria-label="Digit image"
          onChange={event => { if (event.target.files?.[0]) chooseFile(event.target.files[0]); event.target.value = '' }} />
      </div>
      <div className="canvas-tools"><span>Upload an image with one digit.</span>
        <button type="button" disabled={!file || disabled} onClick={() => chooseFile(null)}><Trash2 size={16} /> Remove</button>
      </div>
    </div>
  </>
}
