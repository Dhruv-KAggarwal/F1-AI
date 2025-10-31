import React, { useEffect, useState, useRef } from 'react'

// Single-file dashboard component. Mount in a Vite/React app or include with a tiny wrapper.
export default function Dashboard(){
  const [connected, setConnected] = useState(false)
  const [events, setEvents] = useState([])
  const wsRef = useRef(null)

  useEffect(() => {
    const ws = new WebSocket('ws://localhost:8000/ws')
    wsRef.current = ws
    ws.onopen = () => setConnected(true)
    ws.onclose = () => setConnected(false)
    ws.onmessage = (ev) => {
      try{
        const msg = JSON.parse(ev.data)
        if(msg.type === 'infer') pushEvent(msg.data)
        else if(msg.type === 'inspect') pushEvent({...msg.data, inspect:true})
      }catch(e){ console.error(e) }
    }
    return ()=>{ ws.close() }
  }, [])

  function pushEvent(e){
    setEvents(prev => [e, ...prev].slice(0,300))
  }

  async function markLabel(tx_id, label){
    try{
      await fetch('http://127.0.0.1:8000/inspect', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({tx_id, label})})
    }catch(e){ console.error(e) }
  }

  return (
    <div style={{padding:16,fontFamily:'Inter, sans-serif',background:'#071023',color:'#e6eef8',height:'100vh'}}>
      <header style={{display:'flex',justifyContent:'space-between',alignItems:'center'}}>
        <h3>RL Anomaly Detector — Live Demo</h3>
        <div style={{fontSize:12}}>{connected? 'WS connected' : 'WS disconnected'}</div>
      </header>
      <div style={{display:'grid',gridTemplateColumns:'1fr 300px',gap:12,marginTop:12}}>
        <section style={{background:'#0b1220',padding:12,borderRadius:8,overflow:'auto',height:'80vh'}}>
          {events.map((e,i)=> (
            <EventRow key={e.tx_id + '-' + i} e={e} onMark={markLabel} />
          ))}
        </section>
        <aside style={{background:'#071422',padding:12,borderRadius:8,height:'80vh'}}>
          <h4>Metrics</h4>
          <div style={{fontSize:13}}>Stream rate: ~8 tx/s (demo)</div>
          <div style={{marginTop:12}}>Inspection budget used: demo-only</div>
        </aside>
      </div>
    </div>
  )
}

function EventRow({e, onMark}){
  const rec = e.rec_err || 0
  const style = {padding:10,marginBottom:8,display:'flex',justifyContent:'space-between',alignItems:'center',borderRadius:6,background: rec>0.5? '#3b0b0b' : (rec>0.2? '#3b2d07':'#052e16')}
  return (
    <div style={style}>
      <div style={{flex:1}}>
        <div style={{fontWeight:700}}>{e.tx_id}</div>
        <div style={{fontSize:12,opacity:0.85}}>rec_err: {rec.toFixed(3)} novelty: {(e.novelty||0).toFixed(2)}</div>
      </div>
      <div style={{display:'flex',gap:8,alignItems:'center'}}>
        <button onClick={()=> onMark(e.tx_id,'true_positive')} style={{padding:'6px 8px',borderRadius:6}}>TP</button>
        <button onClick={()=> onMark(e.tx_id,'false_positive')} style={{padding:'6px 8px',borderRadius:6}}>FP</button>
      </div>
    </div>
  )
}
