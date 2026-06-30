import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App.jsx'

function MyApp(){
  return <>
  <h1>mY nEw app</h1>
  </>
}

const AnotherElement = (
  <a href="http://google.com" target='_blank'>Visit Google</a>
)
createRoot(document.getElementById('root')).render(
  
    App()

 
)
