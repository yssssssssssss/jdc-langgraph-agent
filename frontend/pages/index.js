import { useState, useEffect, useRef } from 'react';
import axios from 'axios';

const API_BASE_URL = 'http://localhost:7000';

export default function Home() {
  const [file, setFile] = useState(null);
  const [taskId, setTaskId] = useState(null);
  const [log, setLog] = useState([]);
  const [isProcessing, setIsProcessing] = useState(false);
  const [results, setResults] = useState([]);
  const [error, setError] = useState('');
  const [analysisTypes, setAnalysisTypes] = useState([]);
  const [selectedAnalysisType, setSelectedAnalysisType] = useState('DEFAULT');

  const logContainerRef = useRef(null);
  const intervalRef = useRef(null);

  // Auto-scroll log view
  useEffect(() => {
    if (logContainerRef.current) {
      logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
    }
  }, [log]);

  // Cleanup interval on component unmount
  useEffect(() => {
    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
      }
    };
  }, []);

  // Fetch available analysis types on component mount
  useEffect(() => {
    const fetchAnalysisTypes = async () => {
      try {
        const response = await axios.get(`${API_BASE_URL}/api/analysis-types`);
        setAnalysisTypes(response.data.analysis_types);
      } catch (err) {
        console.error('Failed to fetch analysis types:', err);
      }
    };
    fetchAnalysisTypes();
  }, []);

  const resetState = () => {
    setFile(null);
    setTaskId(null);
    setLog([]);
    setIsProcessing(false);
    setResults([]);
    setError('');
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
    }
  };

  const handleFileChange = (e) => {
    resetState();
    setFile(e.target.files[0]);
  };

  const handleUpload = async (analysisType = selectedAnalysisType) => {
    if (!file) {
      setError('Please select a file first.');
      return;
    }
    resetState();
    setIsProcessing(true);
    
    const selectedConfig = analysisTypes.find(type => type.type === analysisType);
    const analysisName = selectedConfig ? selectedConfig.name : analysisType;
    
    setLog([`[Frontend] Uploading file for ${analysisName} analysis...`]);

    const formData = new FormData();
    formData.append('file', file);
    formData.append('analysis_type', analysisType);

    try {
      const response = await axios.post(`${API_BASE_URL}/api/upload`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });
      const { task_id, analysis_name } = response.data;
      setTaskId(task_id);
      setLog(prev => [...prev, `[Frontend] File uploaded successfully. Starting ${analysis_name} analysis... Task ID: ${task_id}`]);
      pollStatus(task_id);
    } catch (err) {
      setError('File upload failed. Make sure the backend server is running.');
      setIsProcessing(false);
    }
  };

  const pollStatus = (currentTaskId) => {
    intervalRef.current = setInterval(async () => {
      try {
        const response = await axios.get(`${API_BASE_URL}/api/status/${currentTaskId}`);
        const { status, log: newLog } = response.data;
        setLog(newLog);

        if (status === 'complete' || status === 'failed') {
          clearInterval(intervalRef.current);
          setIsProcessing(false);
          if (status === 'complete') {
            fetchResults(currentTaskId);
          } else {
            setError('Analysis task failed. Check logs for details.');
          }
        }
      } catch (err) {
        setError('Failed to get task status.');
        setIsProcessing(false);
        clearInterval(intervalRef.current);
      }
    }, 2000);
  };

  const fetchResults = async (currentTaskId) => {
    try {
      setLog(prev => [...prev, '[Frontend] Fetching results...']);
      const response = await axios.get(`${API_BASE_URL}/api/results/${currentTaskId}`);
      setResults(response.data.files || []);
    } catch (err) {
      setError('Failed to fetch results.');
    }
  };

  return (
    <div className="min-h-screen bg-gray-900 text-gray-200 flex flex-col items-center p-4 sm:p-8">
      <div className="w-full max-w-4xl">
        <header className="text-center mb-8">
          <h1 className="text-4xl sm:text-5xl font-bold text-cyan-400">Automated Data Analysis Platform</h1>
          <p className="text-gray-400 mt-2">Upload your CSV/Excel file and get a comprehensive analysis report.</p>
        </header>

        <main className="bg-gray-800 rounded-lg shadow-xl p-6">
          {/* Upload Section */}
          <div className="flex flex-col gap-6">
            <div className="flex flex-col sm:flex-row items-center gap-4">
              <input
                type="file"
                onChange={handleFileChange}
                className="file:mr-4 file:py-2 file:px-4 file:rounded-full file:border-0 file:text-sm file:font-semibold file:bg-cyan-700 file:text-cyan-100 hover:file:bg-cyan-600 flex-grow text-gray-400"
                accept=".csv,.xlsx,.xls"
              />
            </div>
            
            {/* Analysis Type Selection */}
            {file && analysisTypes.length > 0 && (
              <div>
                <h3 className="text-lg font-semibold text-gray-300 mb-4">选择分析类型</h3>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {analysisTypes.map((analysisType) => (
                    <div key={analysisType.type} className="bg-gray-700 rounded-lg p-4 border-2 border-transparent hover:border-cyan-400 transition-colors">
                      <div className="flex justify-between items-start mb-3">
                        <h4 className="text-xl font-bold text-cyan-400">{analysisType.name}</h4>
                        <button
                          onClick={() => handleUpload(analysisType.type)}
                          disabled={isProcessing}
                          className="px-4 py-2 bg-green-600 text-white font-bold rounded-full hover:bg-green-500 disabled:bg-gray-500 disabled:cursor-not-allowed transition-colors text-sm"
                        >
                          {isProcessing ? '处理中...' : '开始分析'}
                        </button>
                      </div>
                      <p className="text-gray-300 text-sm mb-3">{analysisType.description}</p>
                      
                      <div className="space-y-2 text-xs">
                        <div>
                          <span className="text-cyan-300 font-semibold">数据要求: </span>
                          <span className="text-gray-400">{analysisType.data_requirements}</span>
                        </div>
                        <div>
                          <span className="text-cyan-300 font-semibold">图表类型: </span>
                          <span className="text-gray-400">{analysisType.chart_types.join(', ')}</span>
                        </div>
                        <div>
                          <span className="text-cyan-300 font-semibold">使用库: </span>
                          <span className="text-gray-400">{analysisType.required_libraries.join(', ')}</span>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
          {error && <p className="text-red-400 mt-4 text-center">{error}</p>}

          {/* Log & Results Section */}
          {(log.length > 0 || results.length > 0) && (
            <div className="mt-8">
              {/* Log Viewer */}
              <div className="mb-8">
                <h2 className="text-2xl font-semibold text-gray-300 mb-4">Processing Log</h2>
                <div ref={logContainerRef} className="h-64 bg-black rounded-md p-4 font-mono text-sm text-green-400 overflow-y-auto">
                  {log.map((line, index) => (
                    <p key={index} className="whitespace-pre-wrap">{`> ${line}`}</p>
                  ))}
                </div>
              </div>

              {/* Results Viewer */}
              {results.length > 0 && (
                <div>
                  <h2 className="text-2xl font-semibold text-gray-300 mb-4">Analysis Results</h2>
                   <a
                      href={`${API_BASE_URL}/api/download/${taskId}`}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-block mb-6 px-6 py-2 bg-blue-600 text-white font-bold rounded-full hover:bg-blue-500 transition-colors"
                    >
                      Download All Results (.zip)
                    </a>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    {results.map((url, index) => (
                      <div key={index} className="bg-gray-700 rounded-lg p-4">
                        <h3 className="text-lg font-semibold truncate mb-2">{url.split('/').pop()}</h3>
                        {url.endsWith('.png') ? (
                          <img src={url} alt="Chart" className="w-full h-auto rounded-md" />
                        ) : (
                          <a href={url} target="_blank" rel="noopener noreferrer" className="text-cyan-400 hover:underline">
                            View Interactive Chart
                          </a>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}