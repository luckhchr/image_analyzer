interface EvaluationProgressOverlayProps {
  progress: number;
}

export function EvaluationProgressOverlay({ progress }: EvaluationProgressOverlayProps) {
  return (
    <div style={{
      position: 'absolute',
      top: 0,
      left: 0,
      right: 0,
      bottom: 0,
      backgroundColor: 'rgba(0, 0, 0, 0.5)',
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      justifyContent: 'center',
      zIndex: 100,
      pointerEvents: 'none'
    }}>
      <div style={{
        color: 'white',
        fontSize: '18px',
        fontWeight: 'bold',
        marginBottom: '15px',
        textShadow: '1px 1px 3px rgba(0,0,0,0.8)'
      }}>
        Evaluating... {progress}%
      </div>
      <div style={{
        width: '200px',
        height: '4px',
        backgroundColor: 'rgba(255,255,255,0.3)',
        borderRadius: '2px',
        overflow: 'hidden'
      }}>
        <div style={{
          width: `${progress}%`,
          height: '100%',
          backgroundColor: '#4caf50',
          transition: 'width 0.2s ease'
        }} />
      </div>
    </div>
  );
}
